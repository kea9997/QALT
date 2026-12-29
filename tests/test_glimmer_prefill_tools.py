"""Prompt scratch lifetimes and Muse tool frame boundaries."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from glimmer import nvfp4 as nv
from glimmer.local_api import (
    InvalidToolCall,
    ToolLoop,
    response_parts,
    response_reasoning,
)


class MemoryTests(unittest.TestCase):
    def test_disjoint_attention_and_reusable_mlp(self):
        for ctx in (262144, 524288):
            for n in (16, 17, 256, 512, 640, 1024, 3072, 4096, 4608):
                size, q, a, attn = nv.scratch_layout(ctx, n)
                self.assertEqual(q, n * 8704 * 2)
                self.assertEqual(a - q, n * 8192)
                self.assertEqual(attn - a, n * 8192)
                self.assertTrue(all(offset % 256 == 0 for offset in (q, a, attn)))
                rows = n if ctx > 262144 else min(n, 512)
                self.assertGreaterEqual(
                    size - attn, max(4 * rows, 16 * nv.DECODE_SPLITS) * 32 * 132 * 4
                )
                self.assertGreaterEqual(size, n * nv.FF * 4)
        self.assertEqual(
            nv.memory(262144, 4608) - nv.memory(262144, 4608, sparse=False), 52 * 2**20
        )

    def test_pressure_steps_do_not_exceed_budget(self):
        for sparse in (False, True):
            for n in (1024, 2048, 3072, 4096, 4608):
                need = nv.prefill_bytes(262144, n, sparse)
                self.assertEqual(nv.fit_prefill(262144, 4608, need, sparse), n)
                self.assertLess(nv.fit_prefill(262144, 4608, need - 1, sparse), n)
            self.assertEqual(nv.fit_prefill(3072, 3072, 10**12, sparse), 3072)
            self.assertEqual(nv.fit_prefill(262144, 4608, 0, sparse), 512)

    def test_last_layer_writes_kv_even_without_logits(self):
        e = nv.Engine.__new__(nv.Engine)
        e.embedding = Mock()
        e.g = Mock()
        e.norm = e.x = e.r = e.ids = e.gu = e.y = None
        e.z = e.a = e.q = e.trig = e.start = None
        e.draft = None
        e.layers = [Mock() for _ in range(52)]
        e.output = Mock()
        e.write_attention = Mock()
        e.forward(2048, 0, None)
        self.assertEqual(e.write_attention.call_count, 51)
        self.assertEqual(e.g.launch.call_args.args[0], "writekv")
        self.assertEqual(e.g.launch.call_args.args[5], e.layers[-1].kv)
        e.layers[-1].o.assert_not_called()
        e.output.assert_not_called()
        e.forward(2048, 1, None)
        self.assertEqual(e.write_attention.call_count, 103)
        e.layers[-1].o.assert_called_once()
        e.output.assert_called_once()


class Frames(unittest.TestCase):
    def test_complete_no_argument_call(self):
        for end in ("<|eom|>", "<|eot|>", "<|endoftext|>", ""):
            s = " to=status<|message|> \n" + end
            text, calls = response_parts(
                s,
                {"status": {"parameters": {"type": "object", "properties": {}}}},
                True,
            )
            self.assertFalse(text)
            self.assertEqual(len(calls), 1)
            self.assertEqual(
                calls[0]["function"], {"name": "status", "arguments": "{}"}
            )
            self.assertEqual(response_parts(s, {"status": {}}, False), ("", []))
            with self.assertRaises(InvalidToolCall):
                response_parts(s, {"status": {}}, True, native_stop=False)

    def test_duplicate_keys_in_envelope_and_argument_history(self):
        from glimmer.agent_tools import load_unique_json
        from glimmer.local_api import normalize

        for body in (b'{"tools":[],"tools":[]}', b'{"args":{"path":"a","path":"b"}}'):
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_unique_json(body)
        call = {
            "function": {"name": "do", "arguments": '{"id":0,"id":1}'},
            "type": "function",
        }
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            normalize(
                {
                    "messages": [
                        {"role": "assistant", "content": "", "tool_calls": [call]}
                    ]
                }
            )
        self.assertEqual(load_unique_json('{"x":"id, id"}'), {"x": "id, id"})

    def test_no_guessing(self):
        s = " to=status<|message|>"
        for schema in (
            {"required": ["cmd"]},
            {"properties": {"x": {}}},
            {"type": "array"},
            {"oneOf": [{}]},
            {"minProperties": 1},
            None,
        ):
            with self.assertRaises(InvalidToolCall):
                response_parts(s, {"status": {"parameters": schema}}, True)
        with self.assertRaises(InvalidToolCall):
            response_parts(s, {}, True)
        with self.assertRaises(InvalidToolCall):
            response_parts(s + "<atem:", {"status": {}}, True)

    def test_private_use_characters_and_private_frame(self):
        chars = "".join(chr(0xF2602 + i) for i in range(4))
        private = " to=self<|message|>" + chars + "<|eom|>"
        s = private + "<|start|>assistant to=user<|message|>" + chars + "!"
        self.assertEqual(response_parts(s, {}, True), (chars + "!", []))
        self.assertEqual(response_reasoning(s), chars)
        msg = (
            private
            + '<|start|>assistant to=echo<|message|><atem:function_calls><atem:invoke name="echo"><atem:parameter name="s">'
            + chars
            + "</atem:parameter></atem:invoke></atem:function_calls>"
        )
        calls = response_parts(msg, {"echo": {}}, True)[1]
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"s": chars})

    def test_only_closed_draft_in_private_frame_is_interrupted(self):
        t = SimpleNamespace(decode=lambda seq: "".join(map(chr, seq)))
        body = "<atem:function_calls>" + "x" * 130 + "</atem:function_calls>" * 9
        for target in ("user", "echo", "commentary", "self"):
            guard = ToolLoop(t, 4096, {"echo": {}})
            tokens = list(map(ord, " to=" + target + "<|message|>" + body))
            self.assertEqual(guard(tokens), target == "self")
        valid = (
            " to=self<|message|><atem:function_calls>"
            + "x" * 130
            + "</atem:function_calls>"
        )
        self.assertFalse(ToolLoop(t, 4096, {"echo": {}})(list(map(ord, valid))))
