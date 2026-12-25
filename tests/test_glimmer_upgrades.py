"""Unit tests for DS_SM86-inspired QALT upgrades: multi-slot LRU, guards, stop sequences, block KV, and selective prefill."""

import ctypes as C
import unittest
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

import numpy as np

from glimmer.block_kv import (
    BlockKvConfig,
    BlockKvStore,
    ComputeSegment,
    CopySegment,
    token_hash,
)
from glimmer.guards import (
    DEFAULT_MAX_REPEAT_TOKEN,
    NonFiniteLogits,
    RepeatTokenGuard,
    StopSequenceFilter,
    check_finite_logits,
    parse_max_repeat_token,
)
from glimmer.host_prefix import HostPrefix
from glimmer.local_api import (
    Handler,
    is_cross_turn_tool_loop,
    resolve_stop_sequences,
    tool_call_signature,
)
from glimmer.nvfp4 import STOP, VOCAB, Engine, Sampler
from glimmer.selective_prefill import SelectivePrefillConfig, select_prompt_tokens


class GuardTests(unittest.TestCase):
    def test_non_finite_logits_rejects_nan_and_inf(self):
        good = np.array([0.0, 1.5, -2.0], dtype=np.float32)
        check_finite_logits(good)
        for bad in (
            np.array([1.0, np.nan, 0.0], dtype=np.float32),
            np.array([np.inf, 0.0], dtype=np.float32),
            np.array([0.0, -np.inf], dtype=np.float32),
        ):
            with self.assertRaises(NonFiniteLogits):
                check_finite_logits(bad)
        raw = np.zeros(VOCAB, dtype=np.float32)
        raw[10] = np.nan
        with self.assertRaises(NonFiniteLogits):
            Sampler(temperature=0.6, seed=1).select(raw)

    def test_repeat_token_guard_emitted_streak_and_reset(self):
        self.assertEqual(parse_max_repeat_token(None), DEFAULT_MAX_REPEAT_TOKEN)
        self.assertEqual(parse_max_repeat_token("0"), DEFAULT_MAX_REPEAT_TOKEN)
        self.assertEqual(parse_max_repeat_token("bad"), DEFAULT_MAX_REPEAT_TOKEN)
        self.assertEqual(parse_max_repeat_token("12"), 12)
        guard = RepeatTokenGuard(4)
        self.assertFalse(guard.observe(7))
        self.assertFalse(guard.observe(7))
        self.assertFalse(guard.observe(7))
        self.assertFalse(guard.observe(8))
        self.assertEqual(guard.streak, 1)
        for _ in range(2):
            self.assertFalse(guard.observe(8))
        self.assertTrue(guard.observe(8))
        self.assertTrue(guard.tripped)
        self.assertTrue(guard.observe(9))

    def test_stop_sequence_filter_chunk_boundaries_and_overlap(self):
        flt = StopSequenceFilter(["</end>", "END", "EN"])
        out = ""
        for ch in "안녕 </en":
            out += flt.push(ch)
        self.assertEqual(out, "안녕 ")
        self.assertFalse(flt.stopped)
        out += flt.push("d> 무시할 텍스트")
        self.assertTrue(flt.stopped)
        self.assertEqual(flt.matched, "</end>")
        self.assertEqual(out + flt.finish(), "안녕 ")

        # Longest match at the same earliest position wins ("END" over "EN").
        flt2 = StopSequenceFilter(["EN", "END"])
        res = flt2.push("abcENDxyz")
        self.assertEqual(res, "abc")
        self.assertEqual(flt2.matched, "END")

        # Non-matching partial prefix flushes cleanly on finish().
        flt3 = StopSequenceFilter(["STOP"])
        emitted = flt3.push("hello ST")
        self.assertEqual(emitted, "hello ")
        self.assertEqual(emitted + flt3.finish(), "hello ST")

    def test_resolve_stop_sequences_and_api_streaming(self):
        self.assertEqual(resolve_stop_sequences({}), ())
        self.assertEqual(resolve_stop_sequences({"stop": "END"}), ("END",))
        self.assertEqual(resolve_stop_sequences({"stop": ["A", "B"]}), ("A", "B"))
        for bad in ({"stop": 123}, {"stop": [1]}, {"stop": ["a", "b", "c", "d", "e"]}):
            with self.assertRaises(ValueError):
                resolve_stop_sequences(bad)

        rt = Mock()
        rt.load.return_value.previous = (1, 2)
        rt.selective_prefill_cfg = SelectivePrefillConfig(enabled=False)
        rt.tok.decode.return_value = " to=user<|message|>결과123STOP뒤에버림"
        handler = Mock(monitor=None, streaming=False)

        def generate(ids, limit, **opts):
            out = [10, 11, 12]
            self.assertTrue(opts["stop_when"](out))
            opts["on_tokens"](out)
            return out, {"cached": 0, "tg": 10.0}

        rt.load.return_value.generate.side_effect = generate
        Handler.complete(handler, rt, [1, 2], {}, 128, {"stop": ["STOP"]}, False)
        body = handler.reply.call_args.args[1]
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["choices"][0]["message"]["content"], "결과123")
        rt.load.return_value._clear_active.assert_called_once()


class MultiSlotHostPrefixTests(unittest.TestCase):
    def setUp(self):
        self.mem = patch("glimmer.host_prefix.enough_memory", return_value=True)
        self.mem.start()
        self.addCleanup(self.mem.stop)

    def make_engine(self, budget_bytes):
        e = Engine.__new__(Engine)
        e.host_prefix = HostPrefix(budget_bytes=budget_bytes)
        e.edit_cache = None
        e.layers = [
            Obj(local=True, cap=4096, kv=C.c_void_p(1)),
            Obj(local=False, cap=262144, kv=C.c_void_p(1000)),
        ]
        e.draft = Obj(layers=[Obj(cap=4096, cache=C.c_void_p(2))])
        e.previous_draft = e.draft
        e.g = Mock()
        e.g.get.side_effect = lambda p, n, kind: (p.value, n)
        e.previous = ()
        e.written = 0
        e.draft_floor = 0
        return e

    def test_multi_slot_lru_keeps_two_sessions_and_evicts_oldest(self):
        slot_size = 4096 * 5120 + 20000 * 288
        e = self.make_engine(budget_bytes=slot_size * 2 + 1024)
        s_a = tuple(range(20000))
        s_b = tuple(range(100000, 120000))
        s_c = tuple(range(200000, 220000))

        # Session A active -> Session B arrives -> A archived.
        e.previous, e.written, e.draft_floor = s_a, 20010, 17900
        self.assertEqual(e.host_prefix.swap(e, s_b, 0)[:2], (0, "save"))
        self.assertEqual(len(e.host_prefix.slots), 1)

        # Session B active -> Session C arrives -> B archived; both A and B live in RAM.
        e.previous, e.written, e.draft_floor = s_b, 20010, 17900
        self.assertEqual(e.host_prefix.swap(e, s_c, 0)[:2], (0, "save"))
        self.assertEqual(len(e.host_prefix.slots), 2)

        # Session C active -> Session A returns -> A restored, C archived (evicting B).
        e.previous, e.written, e.draft_floor = s_c, 20010, 17900
        hit, action, _ = e.host_prefix.swap(e, s_a + (99,), 0)
        self.assertEqual((hit, action), (20000, "restore"))
        self.assertEqual(len(e.host_prefix.slots), 2)
        # B and C remain in RAM; C is most recent.
        self.assertEqual(e.host_prefix.saved.tokens, s_c)

        # Now Session D arrives -> A archived, evicting oldest (B), keeping C and A.
        s_d = tuple(range(300000, 320000))
        e.previous, e.previous_draft, e.written, e.draft_floor = (
            s_a,
            e.draft,
            20010,
            17900,
        )
        self.assertEqual(e.host_prefix.swap(e, s_d, 0)[:2], (0, "save"))
        self.assertEqual(len(e.host_prefix.slots), 2)
        stored = [slot.tokens for slot in e.host_prefix.slots]
        self.assertEqual(stored, [s_c, s_a])


class BlockKvStoreTests(unittest.TestCase):
    def make_layers(self, n_tokens):
        return [(np.zeros(n_tokens * 256, np.uint8), np.zeros(n_tokens * 32, np.uint8))]

    def test_reordered_blocks_assemble_with_exact_verification(self):
        cfg = BlockKvConfig(enabled=True, block_tokens=1024, budget_bytes=64 << 20)
        store = BlockKvStore(cfg)
        blk_a = list(range(1000, 2024))
        blk_b = list(range(5000, 6024))
        self.assertTrue(store.insert_block(blk_a, self.make_layers(1024)))
        self.assertTrue(store.insert_block(blk_b, self.make_layers(1024)))

        # Reordered prompt: 100 new tokens + blk_b + 50 gap + blk_a.
        prefix = [99] * 100 + blk_b + [88] * 50 + blk_a
        plan = store.plan_assembly(prefix)
        self.assertEqual(plan.copy_tokens, 2048)
        self.assertEqual(plan.compute_tokens, 150)
        self.assertEqual(
            plan.segments,
            [
                ComputeSegment(0, 100),
                CopySegment(100, 1024, token_hash(blk_b)),
                ComputeSegment(1124, 1174),
                CopySegment(1174, 1024, token_hash(blk_a)),
            ],
        )

    def test_lru_eviction_and_hash_collision_guard(self):
        one_block = 1024 * 288 + 1024 * 4
        cfg = BlockKvConfig(
            enabled=True, block_tokens=1024, budget_bytes=one_block + 64
        )
        store = BlockKvStore(cfg)
        blk1 = list(range(1000, 2024))
        blk2 = list(range(3000, 4024))
        self.assertTrue(store.insert_block(blk1, self.make_layers(1024)))
        self.assertTrue(store.insert_block(blk2, self.make_layers(1024)))
        self.assertFalse(store.contains_hash(token_hash(blk1)))
        self.assertTrue(store.contains_hash(token_hash(blk2)))

        # Same 64-token anchor as blk2, different tail -> must NOT match.
        forged = blk2[:64] + [777] * (1024 - 64)
        plan = store.plan_assembly(forged)
        self.assertEqual(plan.copy_tokens, 0)
        self.assertEqual(plan.compute_tokens, 1024)


class SelectivePrefillTests(unittest.TestCase):
    def test_disabled_default_and_short_prompt_unchanged(self):
        doc = list(range(50000))
        res_off = select_prompt_tokens(doc, SelectivePrefillConfig(enabled=False))
        self.assertFalse(res_off.applied)
        self.assertEqual(res_off.tokens, doc)

        res_short = select_prompt_tokens(
            doc[:10000], SelectivePrefillConfig(enabled=True)
        )
        self.assertFalse(res_short.applied)
        self.assertEqual(res_short.tokens, doc[:10000])

    def test_three_needles_recovered_in_ascending_order(self):
        doc = [7] * 100000
        needles = [
            [90001, 90002, 90003, 90004],
            [90101, 90102, 90103, 90104],
            [90201, 90202, 90203, 90204],
        ]
        for pos, needle in zip((3000, 50000, 90000), needles):
            doc[pos : pos + len(needle)] = needle
        query = (needles[0] + needles[1] + needles[2] + [7] * 256)[:256]
        doc.extend(query)

        cfg = SelectivePrefillConfig(
            enabled=True, min_tokens=32768, budget_tokens=16384
        )
        res = select_prompt_tokens(doc, cfg)
        self.assertTrue(res.applied)
        self.assertLessEqual(res.selected_tokens, 16384)
        # Sink and tail preserved verbatim.
        self.assertEqual(res.tokens[: cfg.sink_tokens], doc[: cfg.sink_tokens])
        self.assertEqual(res.tokens[-cfg.tail_tokens :], doc[-cfg.tail_tokens :])
        # All three needles present in ascending order.
        found_at = []
        for needle in needles:
            idx = next(
                i
                for i in range(len(res.tokens) - len(needle))
                if res.tokens[i : i + len(needle)] == needle
            )
            found_at.append(idx)
        self.assertEqual(found_at, sorted(found_at))

    def test_repeat_breaker_stops_engine_generate(self):
        e = Engine.__new__(Engine)
        e.g = Mock(allocated=0)
        e.ctx = e.chunk = 4096
        e.native_attention = e.grouped = e.graphs = e.tree = e.prompt_lookup = False
        e.draft = None
        e.run = Mock(return_value=[42])
        e.clear_prefix()
        out, stats = e.generate([1, 2], 100, max_repeat_token=5)
        self.assertEqual(out, [42] * 5)
        self.assertTrue(stats["repeat_breaker"])
        self.assertNotIn(STOP[0], out)


class CrossTurnToolLoopTests(unittest.TestCase):
    @staticmethod
    def call(name, args):
        return {
            "id": "call_x",
            "type": "function",
            "function": {"name": name, "arguments": args},
        }

    def test_signature_invariant_to_arg_and_call_order(self):
        c1 = [
            self.call("web_fetch", {"url": "https://a.test", "mode": "text"}),
            self.call("read", '{"file_path": "x.py", "offset": 0}'),
        ]
        c2 = [
            self.call("read", {"offset": 0, "file_path": "x.py"}),
            self.call("web_fetch", '{"mode": "text", "url": "https://a.test"}'),
        ]
        self.assertEqual(tool_call_signature(c1), tool_call_signature(c2))

    def test_idempotent_repeat_blocked_and_resets_after_user_or_change(self):
        fetch_a = [self.call("web_fetch", {"url": "https://a.test"})]
        fetch_b = [self.call("web_fetch", {"url": "https://b.test"})]
        history = [
            {"role": "user", "content": "check"},
            {"role": "assistant", "tool_calls": fetch_a},
            {"role": "tool", "content": "result"},
        ]
        self.assertTrue(is_cross_turn_tool_loop(history, fetch_a))
        self.assertFalse(is_cross_turn_tool_loop(history, fetch_b))
        reset = [*history, {"role": "user", "content": "check again"}]
        self.assertFalse(is_cross_turn_tool_loop(reset, fetch_a))

    def test_shell_allows_one_rerun_and_blocks_third(self):
        cmd = [self.call("pwsh", {"command": "echo hi"})]
        h1 = [
            {"role": "user", "content": "run"},
            {"role": "assistant", "tool_calls": cmd},
            {"role": "tool", "content": "hi"},
        ]
        self.assertFalse(is_cross_turn_tool_loop(h1, cmd))
        h2 = [
            *h1,
            {"role": "assistant", "tool_calls": cmd},
            {"role": "tool", "content": "hi"},
        ]
        self.assertTrue(is_cross_turn_tool_loop(h2, cmd))

    def test_period2_alternating_cycle_detected(self):
        a = [self.call("web_fetch", {"url": "https://a.test"})]
        b = [self.call("web_fetch", {"url": "https://b.test"})]
        history = [
            {"role": "user", "content": "loop"},
            {"role": "assistant", "tool_calls": a},
            {"role": "tool", "content": "ra"},
            {"role": "assistant", "tool_calls": b},
            {"role": "tool", "content": "rb"},
            {"role": "assistant", "tool_calls": a},
            {"role": "tool", "content": "ra"},
        ]
        self.assertTrue(is_cross_turn_tool_loop(history, b))

    def test_complete_blocks_repeated_web_fetch_and_recovers_to_user(self):
        fetch_a = [self.call("web_fetch", '{"url":"https://a.test"}')]
        messages = [
            {"role": "user", "content": "search"},
            {"role": "assistant", "tool_calls": fetch_a},
            {"role": "tool", "content": "already fetched"},
        ]
        functions = {
            "web_fetch": {
                "name": "web_fetch",
                "parameters": {
                    "type": "object",
                    "properties": {"url": {"type": "string"}},
                },
            }
        }
        rt = Mock()
        rt.load.return_value.previous = ()
        rt.selective_prefill_cfg = SelectivePrefillConfig(enabled=False)
        rt.tok.encode.return_value = [99]
        rt.tok.decode.side_effect = [
            ' to=web_fetch<|message|><atem:function_calls><atem:invoke name="web_fetch"><atem:parameter name="url">https://a.test</atem:parameter></atem:invoke></atem:function_calls><|eom|>',
            "직전 결과를 요약했습니다.<|eot|>",
        ]
        rt.load.return_value.generate.side_effect = [
            (
                [1, 2, STOP[0]],
                {
                    "cached": 0,
                    "tg": 10.0,
                    "steps": 1,
                    "proposed": 1,
                    "accepted": 1,
                    "lookup_steps": 0,
                    "fused_steps": 0,
                    "verify_widths": {},
                    "generated": 3,
                    "prefill_s": 0.1,
                    "decode_s": 0.2,
                },
            ),
            (
                [3, 4, STOP[0]],
                {
                    "cached": 0,
                    "tg": 10.0,
                    "steps": 1,
                    "proposed": 1,
                    "accepted": 1,
                    "lookup_steps": 0,
                    "fused_steps": 0,
                    "verify_widths": {},
                    "generated": 3,
                    "prefill_s": 0.1,
                    "decode_s": 0.2,
                },
            ),
        ]
        handler = Mock(monitor=None, streaming=False)
        Handler.complete(
            handler, rt, [10, 11], functions, 1024, {}, False, messages=messages
        )
        body = handler.reply.call_args.args[1]
        msg = body["choices"][0]["message"]
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertNotIn("tool_calls", msg)
        self.assertEqual(msg["content"], "직전 결과를 요약했습니다.")


class PhraseLoopGuardAndPolicyTests(unittest.TestCase):
    def test_phrase_loop_detects_multitoken_cycle_and_resets(self):
        from glimmer.guards import PhraseLoopGuard

        g = PhraseLoopGuard()
        phrase = [10, 20, 30, 40]
        tripped = False
        for _ in range(7):
            for tok in phrase:
                if g.observe(tok):
                    tripped = True
                    break
            if tripped:
                break
        self.assertTrue(tripped)
        self.assertEqual(g.period, 4)
        g.reset()
        self.assertFalse(g.tripped)
        self.assertEqual(g.period, 0)

    def test_phrase_loop_skips_uniform_runs_and_benign_code(self):
        from glimmer.guards import PhraseLoopGuard

        g = PhraseLoopGuard()
        for _ in range(40):
            self.assertFalse(g.observe(9))
        g.reset()
        for i in range(120):
            self.assertFalse(g.observe(100 + (i % 7 if i % 3 else i)))

    def test_verify_width_and_default_bf16_first(self):
        import inspect

        from glimmer.nvfp4 import Engine, verify_width

        self.assertEqual(verify_width(49152, 4096, [1] * 6), 16)
        self.assertEqual(verify_width(49152, 100, [2] * 6), 16)
        self.assertEqual(verify_width(49152, 8, [1] * 6), 8)
        self.assertEqual(verify_width(49152, 12, [1] * 6), 12)
        self.assertEqual(verify_width(503, 5, [1] * 6), 16)
        sig = inspect.signature(Engine.__init__)
        self.assertFalse(sig.parameters["v160_attention"].default)

    def test_phrase_loop_triggers_final_transition_inside_reasoning(self):
        from unittest.mock import Mock

        from glimmer.nvfp4 import _FINAL, _SELF, Engine

        e = Engine.__new__(Engine)
        e.g = Mock(allocated=0)
        e.ctx = e.chunk = 4096
        e.native_attention = e.grouped = e.graphs = e.tree = e.prompt_lookup = False
        e.answer_budget = True
        e.number_vocab = None
        e.edit_cache = None
        e.block_kv = None
        e.draft = None
        e.sparse_global = False
        e.layers = [Mock(cap=4096)]
        e.clear_prefix()

        # Emit _SELF header, then repeat a 4-token phrase 6 times (24 tokens),
        # then _FINAL recovery emits 77 and STOP (200008).
        seq = list(_SELF[1:]) + [51, 52, 53, 54] * 6
        calls = iter([[_SELF[0]], *[[t] for t in seq], [77], [200008]])
        batches = []

        def fake_run(ids, pos, scores, layout=None):
            batches.append(list(ids))
            return next(calls)

        e.run = fake_run
        out, stats = e.generate([200008, 200022, 140680], 128)
        self.assertTrue(stats["phrase_recovered"])
        self.assertFalse(stats["repeat_breaker"])
        self.assertTrue(any(b[1:] == list(_FINAL) for b in batches))
        self.assertEqual(out[-2:], [77, 200008])


if __name__ == "__main__":
    unittest.main()
