"""CPU coverage for paired scheduling, per-request state and fallback."""

import queue
import threading
import unittest
from concurrent.futures import CancelledError, Future
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from glimmer.bench_concurrent import compare
from glimmer.guards import NonFiniteLogits
from glimmer.local_api import LocalServer, Runtime, gpu_rows, normalize
from glimmer.nvfp4 import STOP
from glimmer.pair_api import (
    eligible,
    prefer_serial,
    sticky_order,
    try_pair,
)
from glimmer.pair_decode import LaneRequest, PairDecoder, decode_group, slot_capacity


def request(**opts):
    return {"messages": [{"role": "user", "content": "Describe a sunrise"}], **opts}


def fake_pair(nslots=2):
    # Each physical lane proposes its own token on every replay.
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
            paged_kv=None,
            prepare_sampling=Mock(),
            sample_status_host=np.zeros(16, np.int32),
            sample_row=Mock(return_value=31),
            generate=Mock(return_value=([token], {"prefill_s": 0.1})),
        )

    pair.max_slots = nslots
    pair.slots = tuple(lane(11 * (i + 1)) for i in range(nslots))
    return pair


class EditTests(unittest.TestCase):
    def test_fenced_source_only_and_no_cross_request_state(self):
        from glimmer.nvfp4_draft import EditSpan

        source = list(range(100))
        self.assertIsNone(EditSpan.for_request(source, 200))
        self.assertIsNone(EditSpan.for_request([1488] + source, 12))
        a = EditSpan.for_request([1488] + source, 100)
        b = EditSpan.for_request([2223] + source[::-1], 100)
        self.assertIsNone(b.propose(source[:12]))
        self.assertIsNone(a.propose(source[:7]))
        batch, layout, _ = a.propose(source[:12])
        self.assertEqual(batch, source[11:27])
        self.assertEqual(layout[:16].tolist(), list(range(16)))
        for i in range(16):
            start = 16 + 16 * i
            self.assertEqual(layout[start : start + i + 1].tolist(), list(range(i + 1)))
        self.assertIsNone(a.propose(source[:12] + [1000]))
        self.assertEqual(a.propose(source[:28])[0], source[27:43])
        self.assertIsNone(a.propose(source[-10:]))


class PairTests(unittest.TestCase):
    def test_short_head_start_is_bounded_and_preserves_physical_order(self):
        all_slots = [0, 1, 2, 3]
        caps = [256, 128, 240, 64]
        order = [1, 4, 3, 2]
        self.assertEqual(
            decode_group(all_slots, caps, order, [0, 3, 0, 3]), ([1, 3], (8, 8))
        )
        self.assertEqual(
            decode_group(all_slots, caps, order, [0, 4, 0, 4]),
            (all_slots, (4, 4, 4, 4)),
        )
        # A late refill must not repeatedly delay a lane already decoding.
        self.assertEqual(
            decode_group(all_slots, caps, order, [5, 0, 0, 0])[0], all_slots
        )
        self.assertEqual(decode_group(all_slots, [64] * 4, order, [2] * 4)[0], [0, 3])
        self.assertEqual(
            decode_group(all_slots, [64] * 4, order, [3] * 4)[0], all_slots
        )
        self.assertEqual(
            decode_group(all_slots, [2, 16, 4, 1], order, [0] * 4)[0], all_slots
        )

    def test_wide_proposal_uses_budget_then_admission_not_physical_index(self):
        active = [0, 2, 3]
        order = [3, 1, 4, 2]
        for limits, widths in [
            ([32, 0, 128, 128], (8, 4, 4)),
            ([128, 0, 32, 128], (4, 8, 4)),
            ([128, 0, 128, 128], (4, 4, 8)),
        ]:
            self.assertEqual(
                decode_group(active, limits, order, [0] * 4), (active, widths)
            )

    def test_windows_metrics_accept_decimal_temperatures(self):
        with patch(
            "glimmer.local_api.subprocess.check_output",
            return_value="2, 56.12, 22523, 24463\n",
        ):
            self.assertEqual(
                list(
                    gpu_rows("utilization.gpu,temperature.gpu,memory.used,memory.total")
                ),
                [(2, 56, 22523, 24463)],
            )

    def test_prefill_yields_to_short_tail_before_first_long_chunk(self):
        pair = fake_pair()
        a, b = pair.slots
        a.chunk = 1024

        def prefill(ids, limit, **kwargs):
            self.assertEqual(b.draft.verify_tree.call_count, 5)
            return [11], {"prefill_s": 0.5}

        a.generate.side_effect = prefill
        out, first, end = pair.generate([[1] * 4096, [2]], [3, 6])
        self.assertLess(end[1], first[0])
        self.assertEqual(pair.chunk_yields, [5, 0])
        self.assertEqual(out, [[11] * 3, [22] * 6])

    def test_latency_budget_is_bounded_when_peer_has_low_acceptance(self):
        pair = fake_pair()
        a, b = pair.slots
        a.chunk = 1024

        def prefill(ids, limit, on_chunk, **kwargs):
            self.assertEqual(b.draft.verify_tree.call_count, 16)
            on_chunk()
            self.assertEqual(b.draft.verify_tree.call_count, 23)
            return [11], {"prefill_s": 0.5}

        a.generate.side_effect = prefill
        out, _, _ = pair.generate([[1] * 4096, [2]], [3, 64])
        self.assertEqual(list(map(len, out)), [3, 64])

    def test_physical_order_preserves_session_ownership_and_limits(self):
        pair = fake_pair(4)
        for i, lane in enumerate(pair.slots):
            lane.matches_session = lambda label, i=i: label == f"owner{i}"
            lane.select_session = Mock()
            lane.draft_floor = 0
        jobs = [(NS(session_label=f"owner{i}"),) for i in (3, 2)]
        ready = [([12], 4), ([23], 3)]
        order = sticky_order(pair, jobs, ready)
        self.assertEqual(order, (3, 2))
        out, _, _ = pair.generate(
            [[12], [23]], [4, 3], sessions=("owner3", "owner2"), initial_slots=order
        )
        self.assertEqual(out, [[], [], [33] * 3, [44] * 4])
        self.assertEqual(pair.slots[3].previous, (12, 44, 44, 44))
        pair.slots[3].select_session.assert_called_once_with("owner3")
        pair.slots[2].select_session.assert_called_once_with("owner2")
        self.assertTrue(pair.slots[2].generate.call_args.kwargs["reuse"])
        pair.slots[3].ctx = 10
        self.assertNotIn(3, sticky_order(pair, jobs, ready))
        with self.assertRaises(ValueError):
            pair.generate([[12], [23]], [4, 3], initial_slots=(1, 1))

    def test_no_cross_namespace_routing_probe(self):
        lane = NS(
            matches_session=lambda s: s == "A", prefix_length=Mock(return_value=8000)
        )
        for s in ("", "A", "B"):
            self.assertFalse(prefer_serial(lane, (NS(session_label=s),), [1]))
        lane.prefix_length.assert_not_called()
        lane.matches_session = lambda s: not s
        self.assertTrue(prefer_serial(lane, (NS(),), [1]))

    def test_single_request_can_resume_from_fourth_lane(self):
        pair = fake_pair(4)
        d = pair.slots[3]
        d.draft_floor = 0
        d.select_session = Mock()
        out, _, _ = pair.generate(
            [[12], None],
            [3, 0],
            sessions=("client", ""),
            initial_slots=(3,),
            refill=lambda i: None,
        )
        self.assertEqual(out, [[], [], [], [44] * 3])
        self.assertEqual(d.previous, (12, 44, 44))
        pair.slots[0].generate.assert_not_called()

    def test_short_followup_only_prepares_its_bound_lane(self):
        pair = fake_pair(4)
        primary, *_, peer = pair.slots
        primary.previous = peer.previous = tuple(range(200))
        peer.draft_floor = 0

        def bind(label):
            self.assertEqual(label, "client")
            self.assertEqual(len(peer.previous), 200)

        def prefill(*args, **kwargs):
            self.assertEqual(len(peer.previous), 35)
            return [44], {"prefill_s": 0.1}

        peer.select_session = bind
        peer.generate.side_effect = prefill
        pair.generate(
            [list(range(100)), None],
            [2, 0],
            sessions=("client", ""),
            initial_slots=(3,),
            refill=lambda i: None,
        )
        self.assertEqual(len(primary.previous), 200)

    def test_direct_decoder_maps_unbacked_rings_before_prefill(self):
        pair = fake_pair()
        a, b = pair.slots
        a.g.free_memory.return_value = 2 << 30
        for lane in pair.slots:
            lane.paged_kv = NS(
                capacity=0, mapped_bytes=0, bytes_for=lambda n: 52 << 20, ensure=Mock()
            )
        b.rings = NS(
            mapped_bytes=0, bytes_for=lambda: 334 << 20, map=Mock(), trim=Mock()
        )
        b.generate.side_effect = lambda *args, **kwargs: (
            b.rings.map.assert_called_once() or [22],
            {"prefill_s": 0.1},
        )
        pair.generate([[1], [2]], [1, 1])
        b.paged_kv.ensure.assert_called_once_with(17, shrink=False)
        b.rings.trim.assert_not_called()

    def test_longer_second_prompt_can_reclaim_idle_tail(self):
        pair = fake_pair(4)
        a, b, c, d = pair.slots
        a.paged_kv = NS(capacity=16384)
        for lane in [b, c, d]:
            lane.rings = NS(trim=Mock())
            lane.paged_kv = NS(ensure=Mock())
        pair.reserve_lane = Mock(side_effect=[True, False, True])
        self.assertTrue(pair.reserve_batch([4096, 8192]))
        d.rings.trim.assert_called_once()
        d.paged_kv.ensure.assert_called_once_with(0, shrink=True)
        for lane in [b, c]:
            lane.rings.trim.assert_not_called()

    def test_full_primary_releases_only_as_many_idle_slots_as_needed(self):
        pair = fake_pair(4)
        a, b, c, d = pair.slots
        a.paged_kv = NS(
            capacity=8192, mapped_bytes=52 << 20, bytes_for=lambda n: 936 << 20
        )
        for lane in [b, c, d]:
            lane.rings = NS(trim=Mock())
            lane.paged_kv = NS(ensure=Mock())
        a.g.free_memory.side_effect = [512 << 20, 896 << 20, 1280 << 20]
        pair.reclaim(262144)
        for lane in [c, d]:
            lane.paged_kv.ensure.assert_called_once_with(0, shrink=True)
            lane.rings.trim.assert_called_once()
        b.rings.trim.assert_not_called()

    def test_narrow_secondary_cannot_drop_or_skip_fifo_head(self):
        pair = fake_pair(4)
        pair.slots[2].ctx = 32
        pair.slots[3].ctx = 32
        out, _, _ = pair.batch([[1], [2], [3] * 40, [4]], [4, 2, 2, 2])
        self.assertEqual([len(x) for x in out], [4, 2, 2, 2])
        self.assertEqual(out[2], [22, 22])
        self.assertEqual(pair.admissions, 4)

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

    def test_out_of_range_sampler_does_not_abort_batch(self):
        for key in ("temperature", "top_p", "repetition_penalty"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                normalize(request(**{key: 10**400}))

    @patch("glimmer.local_api.hardware_metrics", return_value={})
    def test_live_metrics_during_peer_completion_and_refill(self, _hardware):
        with patch("glimmer.local_api.TextTokenizer"):
            rt = Runtime(262144, 0)
        pair = fake_pair()
        rt.engine = NS(pair_decoder=pair)
        rt.begin()
        rt.progress(1)
        pair.live_lanes = [(10, 11, 0, 0, 9), (20, 41, 0, 0, 8)]
        with patch("time.perf_counter", return_value=10):
            self.assertEqual(rt.metrics(0)["live"]["tok_s"], 30)
            rt.record(20, {"tg": 20, "cached": 0}, "stop")
            pair.live_lanes[1] = (30, 0, 0, None, None)
            live = rt.metrics(0)["live"]
            self.assertEqual(live["state"], "generating")
            self.assertEqual(live["tok_s"], 10)
            pair.live_lanes[0] = None
            live = rt.metrics(0)["live"]
            self.assertEqual(live["state"], "reading")
            self.assertEqual(live["tok_s"], 0)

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

    def test_dynamic_rows_after_primary_finishes(self):
        pair = fake_pair(4)
        a, b, c, d = pair.slots
        a.decode_options = d.decode_options = NS(shared_kv=True)
        samplers = [NS(top_k=k) for k in (16, 32, 64)]
        for lane, token in ((c, 35), (d, 46)):
            lane.sample_status_host[0] = 2
            lane.sample_row.return_value = token
        waiting = iter(
            [
                LaneRequest([3], 4, sampling=samplers[1]),
                LaneRequest([4] * 4096, 5, sampling=samplers[2]),
            ]
        )
        replays = []
        a.g.replay.side_effect = lambda key, build: replays.append(
            (key, list(pair.layout))
        )
        out, _, _ = pair.generate(
            [[1] * 4096, [2]],
            [2, 3],
            sampling=(samplers[0], None),
            refill=lambda i: next(waiting, None),
        )
        # Indices in both masks stay physical even when row zero changes hands.
        self.assertEqual(
            replays,
            [
                (
                    ("pair", False, 13, 9, (0, 1, 2, 3)),
                    [(0, 0, 4), (1, 4, 4), (2, 8, 4), (3, 12, 4)],
                ),
                (
                    ("pair", False, 12, 8, (1, 2, 3), (8, 4, 4)),
                    [(1, 0, 8), (2, 8, 4), (3, 12, 4)],
                ),
                (("pair", False, 12, 8, (2, 3)), [(2, 0, 8), (3, 8, 8)]),
            ],
        )
        self.assertEqual(
            out, [[11] * 2, [22] * 3, [33, 35, 35, 35], [44, 46, 46, 46, 44]]
        )
        b.prepare_sampling.assert_not_called()
        for lane, sampler, rows in (
            (c, samplers[1], [8, 8, 0]),
            (d, samplers[2], [12, 12, 8]),
        ):
            calls = lane.sample_row.call_args_list
            self.assertEqual([call.args[1] for call in calls], rows)
            self.assertTrue(all(call.args[0] is sampler for call in calls))
        self.assertIs(d.draft.verify_tree.call_args.kwargs["sampling"], samplers[2])
        self.assertEqual(pair.peak_slots, 4)
        self.assertEqual(pair.active_slots, 0)

    def test_live_slots_grow_their_own_kv_before_replay(self):
        pair = fake_pair(4)
        for lane in pair.slots:
            arena = NS(
                capacity=4096,
                mapped_bytes=4096 * 13 * 288,
                bytes_for=lambda n: ((n + 4095) // 4096) * 4096 * 13 * 288,
            )
            lane.g.free_memory.return_value = 4096 << 20
            arena.ensure = Mock(
                side_effect=lambda n, a=arena: setattr(a, "capacity", 8192)
            )
            lane.paged_kv = arena
        snapshots = []
        pair.slots[0].g.replay.side_effect = lambda *_: snapshots.append(
            [e.paged_kv.capacity for e in pair.slots]
        )
        # C needs the next page immediately. D crosses after slot 0 exits.
        pair.batch([[1], [2], [3] * 4081, [4] * 4080], [2, 3, 3, 3])
        self.assertEqual(
            snapshots,
            [
                [4096, 4096, 8192, 4096],
                [4096, 4096, 8192, 8192],
            ],
        )
        for lane in pair.slots[2:]:
            lane.paged_kv.ensure.assert_called_once_with(4097)

    def test_dynamic_batch_eos_refills_finished_slots_in_fifo_order(self):
        pair = fake_pair(4)
        a, _, c, _ = pair.slots
        eos = next(iter(STOP))
        a.draft.host_packet[1] = eos
        # Slots 0 and 2 finish together. Distinct prefill tokens identify the
        # next waiters even if a slot is reused more than once.
        for lane in (a, c):
            lane.generate.side_effect = lambda ids, *args, **kwargs: (
                [ids[0]],
                {"prefill_s": 0.1},
            )
        out, first, end = pair.batch([[i] for i in range(1, 8)], [8, 5, 2, 4, 1, 3, 1])
        self.assertEqual(
            out,
            [
                [1, eos],
                [22] * 5,
                [3, 33],
                [44] * 4,
                [5],
                [6, 33, 33],
                [7],
            ],
        )
        self.assertEqual(pair.admissions, 7)
        self.assertEqual(pair.peak_slots, 4)
        self.assertLessEqual(max(end[0], end[2]), min(first[4], first[5]))
        self.assertLessEqual(end[6], end[1])

    def test_dynamic_sampler_failure_does_not_poison_reused_lane(self):
        pair = fake_pair(4)
        a, _, c, d = pair.slots
        c.sample_status_host[0] = 1
        pending = iter(
            [
                LaneRequest([3], 4, sampling=NS(top_k=16)),
                LaneRequest([4], 2, sampling=NS(top_k=64)),
                LaneRequest([5], 2),
            ]
        )
        finished = []
        pair.generate(
            [[1], [2]],
            [5, 4],
            refill=lambda i, pending=pending: next(pending, None),
            on_finish=lambda i, ids, *_: finished.append((i, len(ids))),
        )
        self.assertIsInstance(pair.errors[2], NonFiniteLogits)
        self.assertEqual(pair.errors[:2] + pair.errors[3:], [None] * 3)
        self.assertEqual(finished, [(3, 2), (3, 2), (1, 4), (0, 5)])
        self.assertEqual(
            [call.args[0][2] for call in a.g.replay.call_args_list], [12, 0, 0]
        )
        self.assertEqual(c.generate.call_count, 1)
        d.generate.assert_called_with([5], 1, reuse=False, sampling=None, tools=False)
        self.assertEqual(d.prepare_sampling.call_count, 1)

    def test_fourth_lane_validates_before_prefill(self):
        shared = NS(top_k=64)
        for req in (
            LaneRequest([4], 2, sampling=shared),
            LaneRequest([4], 2, sampling=NS(top_k=257)),
            LaneRequest([4], 0),
            LaneRequest([4] * 8176, 2),
        ):
            with self.subTest(
                limit=req.limit, length=len(req.ids), sampler=req.sampling
            ):
                pair = fake_pair(4)
                pair.slots[0].ctx = 262144
                pair.slots[1].ctx = pair.slots[2].ctx = 65536
                pending = iter([LaneRequest([3], 3, sampling=shared), req])
                with self.assertRaises(ValueError):
                    pair.generate(
                        [[1], [2]],
                        [3, 3],
                        refill=lambda i, pending=pending: next(pending, None),
                    )
                pair.slots[3].generate.assert_not_called()
                pair.slots[0].g.replay.assert_not_called()

    def test_batch_stays_at_two_when_extra_slots_do_not_fit(self):
        pair = fake_pair()
        pair.max_slots = 4
        pair.grow = Mock(return_value=False)
        out, _, _ = pair.batch([[i] for i in range(6)], [6, 2, 2, 2, 2, 2])
        self.assertEqual(list(map(len, out)), [6, 2, 2, 2, 2, 2])
        self.assertEqual(pair.admissions, 6)
        self.assertEqual(pair.peak_slots, 2)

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

    def test_shutdown_seals_queue_while_owner_finishes(self):
        entered, release = threading.Event(), threading.Event()

        def busy(_):
            entered.set()
            release.wait(4)

        with LocalServer(("127.0.0.1", 0), Mock()) as server:
            server.runtime = NS(idle=0)
            owner = threading.Thread(target=server.serve_forever, args=(0.01,))
            owner.start()
            try:
                first, second = Future(), Future()
                server.pending.put((NS(chat=busy), request(), first))
                self.assertTrue(entered.wait(2))
                waiting = Mock()
                server.pending.put((waiting, request(), second))
                server.shutdown()
                self.assertTrue(server.closing)
                with self.assertRaises(CancelledError):
                    server.submit_chat(waiting, request())
            finally:
                release.set()
                server.shutdown()
                owner.join(2)
            self.assertFalse(owner.is_alive())
            self.assertIsNone(first.result(timeout=0))
            self.assertTrue(second.cancelled())
            waiting.chat.assert_not_called()

    def test_refill_closing_during_preparation_leaves_head_queued(self):
        pair = fake_pair()
        engine = NS(draft=NS(head=True), prefix_length=lambda _: 0, pair_decoder=pair)
        srv = NS(
            runtime=NS(
                engine=engine, legacy_decode=False, begin=Mock(), active_since=1
            ),
            dashboard=None,
            pending=queue.Queue(),
            closing=False,
        )

        def prep(api, rt, req, slot):
            if req["i"] == 2:
                srv.closing = True
            return [req["i"]], 5 if req["i"] == 0 else 2, False, [], {}

        def flow(*args):
            yield engine, {"on_tokens": Mock()}

        jobs = [(NS(completion_flow=flow), request(i=i), Future()) for i in range(3)]
        srv.pending.put(jobs[2])
        with patch("glimmer.pair_api.prepare", side_effect=prep):
            self.assertTrue(try_pair(srv, jobs[:2], NS(TemplateError=ValueError)))
        self.assertIs(srv.pending.get_nowait(), jobs[2])
        self.assertFalse(jobs[2][2].done())
        for _, _, done in jobs[:2]:
            self.assertIsNone(done.result(timeout=0))

    def test_fallback_keeps_fifo_and_errors_separate(self):
        srv = NS(
            pair_decode=True,
            runtime=NS(backend="nvfp4"),
            pending=queue.Queue(),
            closing=False,
        )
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
        srv = NS(
            pair_decode=True,
            runtime=NS(backend="nvfp4"),
            pending=queue.Queue(),
            closing=False,
        )
        a, b = [(Mock(), request(), Future()) for _ in range(2)]
        srv.pending.put(b)
        with patch("glimmer.pair_api.try_pair", side_effect=RuntimeError("graph")):
            LocalServer.dispatch(srv, a)
        for handler, _, future in (a, b):
            self.assertIsInstance(future.exception(), RuntimeError)
            handler.chat.assert_not_called()
