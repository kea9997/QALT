"""CPU-only Glimmer chat continuation, local HTTP and tool framing checks."""

import io
import json
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from http.client import HTTPConnection
from types import SimpleNamespace
from unittest.mock import Mock, patch

from glimmer.__main__ import answer
from glimmer.local_api import (
    MODEL,
    Handler,
    InvalidToolCall,
    LocalServer,
    MissingAnswer,
    StreamText,
    generation_error,
    normalize,
    response_parts,
)
from glimmer.nvfp4 import STOP
from glimmer.nvfp4_chat import interact, prepare_chat, ui


class ChatTests(unittest.TestCase):
    def test_stream_utf8_and_private_tool_frames(self):
        tok = Mock()
        tok.decode.side_effect = lambda ids: bytes(ids).decode("utf8", "replace")
        output = StreamText(tok)
        encoded = (
            " to=self<|message|>private to=user<|message|>hidden<|eom|>"
            "<|start|>assistant to=tool<|message|>secret<|eom|>"
            "<|start|>assistant to=user<|message|>한글 🏠"
        ).encode()
        for i in range(1, len(encoded) + 1):
            visible = output.visible(encoded[:i])
            if visible:
                self.assertTrue("한글 🏠".startswith(visible))
        self.assertEqual(visible, "한글 🏠")
        self.assertLess(
            sum(len(c.args[0]) for c in tok.decode.call_args_list), 2 * len(encoded)
        )

    def test_generation_errors_do_not_trigger_context_recovery(self):
        for exc, code in (
            (InvalidToolCall("SECRET"), "invalid_tool_call"),
            (MissingAnswer("SECRET"), "missing_answer"),
            (ValueError("SECRET"), "invalid_generation"),
            (MemoryError("SECRET"), "allocation_failed"),
            (RuntimeError("SECRET"), "engine_error"),
        ):
            error = generation_error(exc)["error"]
            self.assertEqual(error["code"], code)
            self.assertNotRegex(
                error["message"], r"SECRET|token limit|context length|max_tokens"
            )

    def test_opt_in_summary_only(self):
        original = "Target ~14000 tokens. Be CONCRETE"
        msgs = [{"role": role, "content": original} for role in ("system", "user")]
        req = {"messages": msgs, "qalt_task": "compression", "reasoning_effort": "low"}
        changed, _, _, limit, effort = normalize(req)
        self.assertEqual((limit, effort), (8192, "low"))
        self.assertEqual(changed[0]["content"], "Target ~4096 tokens. Be CONCRETE")
        self.assertEqual(changed[1]["content"], original)
        self.assertEqual(msgs[0]["content"], original)
        self.assertEqual(normalize({"messages": msgs})[0], msgs)
        self.assertEqual(normalize({**req, "messages": msgs[1:]})[0], msgs[1:])

    def test_api_number_grammar_option(self):
        from glimmer.local_api import Runtime

        with (
            patch("glimmer.local_api.TextTokenizer"),
            patch("glimmer.local_api.Engine") as engine,
            redirect_stdout(io.StringIO()),
        ):
            Runtime(4096, 30).load()
            self.assertTrue(engine.call_args.kwargs["number_grammar"])
            Runtime(4096, 30, number_grammar=False, answer_budget=False).load()
            self.assertFalse(engine.call_args.kwargs["answer_budget"])
            self.assertFalse(engine.call_args.kwargs["number_grammar"])

    def test_answer_budget_is_independent_of_tree_width(self):
        from glimmer.nvfp4 import AnswerBudget

        # A break inside the soft window wins over a later one, even when
        # both are in the same speculative packet. A later EOM cannot cancel it.
        prefix = [328, 19669, 200023] + [9] * 130
        block = [26, 9, 198, 26, 200007, 200022]
        for width in (1, 2, 6):
            budget = AnswerBudget(192, False)
            out = prefix.copy()
            for i in range(0, len(block), width):
                out.extend(budget.clip(out, block[i : i + width]))
                if budget.pending:
                    break
            self.assertTrue(budget.pending)
            self.assertEqual(out, prefix + block[:3])

    def test_answer_budget_limits_and_natural_frames(self):
        from glimmer.nvfp4 import AnswerBudget

        prefix = [328, 19669, 200023]
        for limit, numeric, keep in (
            (32, False, 16),
            (192, False, 144),
            (256, False, 128),
            (192, True, 180),
        ):
            budget = AnswerBudget(limit, numeric)
            block = budget.clip(prefix, [9] * limit)
            self.assertEqual(len(block) + len(prefix), keep)
            self.assertTrue(budget.pending)
        for start, block in (
            ([328, 76976, 200023], [10] * 20),
            (prefix + [200007], [10] * 20),
            (prefix, [10, 200007] + [10] * 16),
            (prefix, [10] * 9 + [200008]),
        ):
            budget = AnswerBudget(32, False)
            self.assertEqual(budget.clip(start, block), block)
            self.assertFalse(budget.pending)

    def test_budget_replaces_unseen_suffix_and_restarts_draft(self):
        from glimmer.nvfp4 import Engine

        e = Engine.__new__(Engine)
        e.g = Mock(allocated=0)
        e.ctx = e.chunk = 4096
        e.native_attention = e.grouped = e.graphs = e.tree = e.prompt_lookup = True
        e.draft = Mock(excluded=frozenset())
        e.draft.verify_tree.side_effect = [
            [19669, 200023, 9, 9, 9, 9, 26, 123, 456],
            [200008],
        ]
        e.run = Mock(side_effect=[[328], [55]])
        e.clear_prefix()
        prompt = [200008, 200022, 140680]
        frames = []
        out, stats = e.generate(
            prompt, 32, reuse=True, on_tokens=lambda ids: frames.append(list(ids))
        )
        markers = [200007, 200022, 140680, 328, 76976, 200023]
        self.assertEqual(stats["answer_transition"], 8)
        self.assertEqual(stats["accepted"], 6)
        self.assertEqual(out[8:], markers + [55, 200008])
        self.assertTrue(all(frame == out[: len(frame)] for frame in frames))
        e.run.assert_called_with([26, *markers], 10, 1)
        e.draft.commit.assert_called_with(7)
        e.draft.begin_tree.assert_called_with(17)
        self.assertEqual(e.previous, (*prompt, *out[:-1]))

    def test_budget_forced_frame_applies_numeric_grammar(self):
        from glimmer.number_grammar import NumberGrammar
        from glimmer.nvfp4 import Engine

        e = Engine.__new__(Engine)
        e.g = Mock(allocated=0)
        e.ctx = e.chunk = 4096
        e.native_attention = e.grouped = e.graphs = True
        e.draft = None
        # The first token after the transition would be a percent sign.
        e.run = Mock(
            side_effect=[[328], [19669], [200023]] + [[9]] * 17 + [[17], [200008]]
        )
        rule = NumberGrammar(frozenset([33]))

        def choose_digit(grammar, row):
            self.assertEqual(row, 0)
            self.assertTrue(grammar.active)
            self.assertTrue(grammar.consume(33))
            return 33

        e.numeric_argmax = Mock(side_effect=choose_digit)
        with patch.object(NumberGrammar, "for_prompt", return_value=rule):
            out, stats = e.generate([200008, 200022, 140680], 32)
        self.assertEqual(stats["answer_transition"], 20)
        e.numeric_argmax.assert_called_once_with(rule, 0)
        self.assertEqual(out[-2:], [33, 200008])

    def test_budget_opt_out_tools_and_continuations(self):
        from glimmer.nvfp4 import Engine

        header = [200008, 200022, 140680]
        for enabled, tools, prompt, limit in (
            (False, False, header, 32),
            (True, True, header, 32),
            (True, False, header + [328, 19669, 200023], 32),
            (True, False, header, 31),
        ):
            e = Engine.__new__(Engine)
            e.g = Mock(allocated=0)
            e.ctx = e.chunk = 4096
            e.native_attention = e.grouped = e.graphs = True
            e.draft = None
            e.answer_budget = enabled
            e.run = Mock(side_effect=[[328], [19669], [200023]] + [[9]] * limit)
            out, stats = e.generate(prompt, limit, tools=tools)
            self.assertEqual(len(out), limit)
            self.assertEqual(stats["answer_transition"], 0)
            self.assertNotIn(200007, out)

    def test_output_constraint_needs_context(self):
        from glimmer.nvfp4_chat import prepare_request

        tok = Mock()
        for text, enabled in (
            ("The only passenger left at dawn. Write a mystery.", True),
            ("Which shapes have exactly three sides? Briefly explain.", True),
            ("The train has just arrived. Write a scene.", True),
            ("Reply with just the word.", False),
            ("Return only the first field.", False),
            ("Return exactly three lines.", False),
            ("Provide a JSON array only.", False),
            ("No explanation. Digits only.", False),
            ("Give only the number. Briefly explain.", False),
        ):
            messages = [{"role": "user", "content": text}]
            _, short = prepare_request(tok, messages, "low", 192, concise=True)
            self.assertEqual(short, enabled, text)
            self.assertEqual(tok.apply_chat_template.call_args.args[0][-1], messages[0])

    def test_code_and_explanation_instructions(self):
        from glimmer.nvfp4_chat import _BRIEF, _CODE, _REASON, concise_instruction

        for text in (
            "Write a Rust iterator over positive integers.",
            "Swift에서 Codable로 간단한 구조체 예제를 보여 줘.",
            "Give a Python data class and parser for records.",
        ):
            self.assertEqual(concise_instruction(text), _CODE)
        for text in (
            "Write a record of our meeting.",
            "Create a plan for a class of 20.",
            "Write a story about a wind generator.",
        ):
            self.assertEqual(concise_instruction(text), _BRIEF)
        for text in ("Briefly explain why.", "간단히 이유를 알려 줘."):
            self.assertEqual(concise_instruction(text), _REASON)

    def test_short_structured_replies(self):
        from glimmer.nvfp4_chat import (
            _BRIEF,
            _PARAGRAPHS,
            _REASON,
            _RECORD_CODE,
            _RECORD_JSON,
            _SENSORY,
            _SHORT_SCENE,
            _SNIPPET,
            _STANZAS,
            _WEB,
            concise_instruction,
        )

        rows = "sample 3 | name green | weight 25\n" * 6
        for request, style in (
            ("Python으로 큐 클래스를 구현해 줘.", _SNIPPET),
            ("Show a responsive HTML navigation bar.", _WEB),
            ("간단히 CSS 선택자의 차이를 설명해 줘.", _BRIEF),
            ("Briefly explain CSS selectors.", _REASON),
            ("비 오는 날을 소재로 짧은 콩트를 써 줘.", _SHORT_SCENE),
            ("Compose a five-stanza ode to a river.", _STANZAS),
            ("달리기 여행기 두 문단을 써 줘.", _PARAGRAPHS),
            ("Describe the texture of wet sand.", _SENSORY),
            ("Describe the taste of coffee in six sentences.", _BRIEF),
            ("Write two paragraphs with four sentences each.", _BRIEF),
            ("Explain how to write stanzas.", _BRIEF),
            (rows + "Return these rows as JSON.", _RECORD_JSON),
            (rows + "Write a JavaScript function to sum weights.", _RECORD_CODE),
            ("Explain JSON arrays.", _BRIEF),
        ):
            with self.subTest(request=request):
                self.assertEqual(concise_instruction(request), style)

    def test_concise_prompt_and_fallback(self):
        from glimmer.nvfp4_chat import prepare_request

        tok = Mock()
        tok.apply_chat_template.return_value = [3, 4]
        request = [{"role": "user", "content": "Please make a meal plan."}]
        ids, short = prepare_request(tok, request, "low", 192, concise=True)
        self.assertEqual(ids, [3, 4])
        self.assertTrue(short)
        messages = tok.apply_chat_template.call_args.args[0]
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1:], request)
        self.assertEqual(len(request), 1)
        tok.apply_chat_template.side_effect = [[1, 2, 3], [1]]
        ids, short = prepare_request(tok, request, "low", 192, concise=True, ctx=193)
        self.assertEqual(ids, [1])
        self.assertFalse(short)
        self.assertEqual(tok.apply_chat_template.call_args.args[0], request)

    def test_short_format_respects_constraints(self):
        from glimmer.nvfp4_chat import _WEB, prepare_request

        tok = Mock()
        tok.apply_chat_template.return_value = [1]
        msg = {"role": "user", "content": "Create an accessible HTML form."}
        for effort, limit, tools, expected in (
            ("low", 128, None, True),
            ("low", 256, None, True),
            ("low", 257, None, False),
            ("xhigh", 192, None, False),
            ("low", 192, [{"type": "function"}], False),
        ):
            _, short = prepare_request(
                tok, [msg], effort, limit, tools=tools, concise=True
            )
            self.assertEqual(short, expected)
            sent = tok.apply_chat_template.call_args.args[0]
            self.assertEqual(sent[-1], msg)
            self.assertEqual(sent[0]["content"] == _WEB, expected)
        _, short = prepare_request(
            tok, [msg], "low", 192, concise=True, compact_formats=False
        )
        self.assertTrue(short)
        self.assertNotEqual(
            tok.apply_chat_template.call_args.args[0][0]["content"], _WEB
        )

    def test_strict_inputs_are_unchanged_by_format_hints(self):
        from glimmer.fresh100 import requests
        from glimmer.nvfp4_chat import prepare_request

        tok = Mock()
        tok.apply_chat_template.side_effect = lambda messages, **kw: messages
        checked = 0
        for label, text, expected, cap in requests():
            if expected is None:
                continue
            messages = [{"role": "user", "content": text}]
            previous = prepare_request(
                tok, messages, "low", cap, concise=True, compact_formats=False
            )
            updated = prepare_request(tok, messages, "low", cap, concise=True)
            self.assertEqual(updated, previous, label)
            checked += 1
        self.assertEqual(checked, 19)

    def test_concise_preserves_user_formats_and_system(self):
        from glimmer.nvfp4_chat import prepare_request

        tok = Mock()
        user = {"role": "user", "content": "Suggest two plots."}
        for req, effort, limit, tools in (
            ([user], "high", 192, None),
            ([user], "low", 1024, None),
            ([user], "low", 64, None),
            ([user], "low", 192, [{"type": "function"}]),
            ([{"role": "system", "content": "Use XML."}, user], "low", 192, None),
            ([user, {"role": "assistant", "content": "OK"}, user], "low", 192, None),
            *[
                ([dict(user, content=s)], "low", 192, None)
                for s in (
                    "숫자만 적어 줘.",
                    "400자 정도로 써 줘.",
                    "Give only the integer.",
                    "Please explain in detail.",
                    "Return exactly six characters.",
                )
            ],
        ):
            _, short = prepare_request(
                tok, req, effort, limit, concise=True, tools=tools
            )
            self.assertFalse(short)
            self.assertEqual(tok.apply_chat_template.call_args.args[0], req)
            self.assertEqual(tok.apply_chat_template.call_args.kwargs["tools"], tools)

    def test_concise_budget_has_no_forced_stop(self):
        from glimmer.nvfp4 import AnswerBudget

        for numeric, hard in ((False, 56), (True, 180)):
            policy = AnswerBudget(192, numeric, concise=True)
            start = [328, 19669, 200023]
            chunk = policy.clip(start, [9] * 190)
            self.assertEqual(len(chunk) + len(start), hard)
            self.assertTrue(policy.pending)
            self.assertTrue(set(STOP).isdisjoint(chunk))

    def test_number_requests(self):
        from glimmer.number_grammar import wants_number

        for prompt in (
            "승률을 백분율로 숫자만 알려 줘.",
            "숫자만 답해 줘.",
            "소수로 숫자만 적어 주세요.",
            "Return a bare number without units.",
            "What is the quotient? Give only the number.",
            "Digits only.",
        ):
            self.assertTrue(wants_number(prompt), prompt)
        for prompt in (
            "비율을 % 기호를 포함해서 답해 줘.",
            "Include the percent sign. Number only.",
            "단위도 포함해서 숫자만 출력해.",
            "각각 숫자만 답해 줘.",
            "Return a JSON list. Digits only.",
            "이전 요청은 숫자만 답해 줘. 이번에는 풀이도 써 줘.",
            "Translate 'number only' into Korean.",
            "Please explain with an example.",
        ):
            self.assertFalse(wants_number(prompt), prompt)

    def test_number_grammar_resumes_only_a_complete_request(self):
        from glimmer.number_grammar import NumberGrammar

        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda ids, **kwargs: (
            "<|start|>user<|message|>숫자만 답해 줘."
            if 42 in ids
            else "숫자만 답해 줘."
        )
        vocab = (tokenizer, frozenset([33]))
        partial = [200008, 200022, 140680, 328, 76976, 200023, 25, 33, 26]
        g = NumberGrammar.for_prompt(vocab, [1] * 1024 + [42] + partial)
        self.assertTrue(g.active)
        self.assertFalse(g.consume(200008))
        self.assertTrue(g.consume(33))
        self.assertTrue(g.consume(200008))
        truncated = [42] + [1] * 512 + partial
        self.assertIsNone(NumberGrammar.for_prompt(vocab, truncated))
        self.assertIsNone(NumberGrammar.for_prompt(vocab, [42] + partial + [17]))
        self.assertIsNone(NumberGrammar.for_prompt(None, [42] + partial))

    def test_numeric_argmax_before_streaming(self):
        import numpy as np

        from glimmer.number_grammar import NumberGrammar

        g = NumberGrammar(frozenset([33, 738]))
        for tok in [328, 76976, 200023, 25, 738, 26]:
            self.assertTrue(g.consume(tok))
        self.assertFalse(g.consume(200008))
        self.assertTrue(g.consume(33))
        self.assertFalse(g.consume(17))
        self.assertFalse(g.consume(26))
        scores = np.zeros(202048, dtype=np.float32)
        scores[17], scores[33], scores[200008] = 100, 70, 60
        self.assertEqual(g.select(scores), 33)
        scores[200008] = 90
        self.assertEqual(g.select(scores), 200008)

    def test_number_grammar_only_in_user_frame(self):
        from glimmer.number_grammar import NumberGrammar

        g = NumberGrammar(frozenset([33]))
        for tok in [328, 119, 200023, 17, 328, 76976, 200023, 17]:
            self.assertTrue(g.consume(tok))
        self.assertFalse(g.active)
        for tok in [200007, 200022, 140680, 328, 76976, 200023]:
            self.assertTrue(g.consume(tok))
        self.assertTrue(g.active)
        self.assertFalse(g.consume(17))

    def test_speculative_numeric_rejection(self):
        import numpy as np

        from glimmer.number_grammar import NumberGrammar
        from glimmer.nvfp4 import Engine, P

        e = Engine.__new__(Engine)
        e.g = Mock(allocated=0)
        e.g.get.return_value = [7]
        e.ctx = e.chunk = 4096
        e.native_attention = e.grouped = e.graphs = e.tree = e.prompt_lookup = True
        e.path = P(1000)
        e.draft = Mock(excluded=frozenset())
        e.draft.verify_tree.side_effect = [
            [76976, 200023, 33, 17, 123, 200008],
            [33, 200008],
        ]
        e.run = Mock(return_value=[328])
        g = NumberGrammar(frozenset([33]))
        scores = np.zeros(202048)
        scores[26] = 100
        e.numeric_argmax = Mock(side_effect=lambda rule, row: rule.select(scores))
        frames = []
        e.clear_prefix()
        with patch.object(NumberGrammar, "for_prompt", return_value=g):
            out, stats = e.generate(
                [10], 12, reuse=True, on_tokens=lambda ids: frames.append(list(ids))
            )
        self.assertEqual(out, [328, 76976, 200023, 33, 26, 33, 200008])
        self.assertTrue(all(17 not in frame and 123 not in frame for frame in frames))
        self.assertEqual(stats["constrained_steps"], 1)
        e.numeric_argmax.assert_called_once_with(g, 7)
        self.assertEqual(e.draft.verify_tree.call_args_list[-1].args[:2], (5, 26))
        self.assertEqual(e.draft.begin_tree.call_args.args, (7,))
        self.assertEqual(e.previous, (10, *out[:-1]))

    def test_attention_precision(self):
        # Exercise the real layer builder without model files or a GPU.
        from unittest.mock import MagicMock, patch

        from glimmer.nvfp4 import Layer

        engine = MagicMock(ctx=262144, chunk=4608)
        for native, legacy, index, qkv, output in (
            (True, False, 0, False, True),
            (True, False, 3, False, True),
            (True, False, 4, True, True),
            (True, False, 51, True, True),
            (True, True, 0, True, True),
            (False, False, 4, False, False),
        ):
            engine.native_attention = native
            engine.v160_attention = legacy
            with (
                self.subTest(index=index, native=native, legacy=legacy),
                patch("glimmer.nvfp4.Linear") as linear,
            ):
                Layer(engine, MagicMock(), index)
                q, o, gate_up, down = linear.call_args_list
                self.assertIs(q.kwargs["residual"], qkv)
                self.assertIs(o.kwargs["residual"], output)
                self.assertTrue(q.kwargs["prefill"] and o.kwargs["prefill"])
                self.assertTrue(gate_up.args[4] and down.args[4])

    def test_language_override(self):
        for language in ("en", "ko"):
            with patch.dict(os.environ, QALT_LANG=language):
                self.assertEqual(ui("ko", "en"), language)

    def test_continue(self):
        engine = Mock(ctx=2000, previous=())
        tok = Mock()
        tok.apply_chat_template.return_value = [10]
        tok.decode.side_effect = lambda ids, **kwargs: (
            " to=user<|message|>" + ("abc" if len(ids) <= 2 else "abcdef")
        )
        calls = []

        def generate(ids, limit, on_tokens, reuse, concise=False):
            calls.append(ids)
            out = [11, 12] if len(calls) == 1 else [13, STOP[0]]
            on_tokens(out)
            return out, {}

        engine.generate.side_effect = generate
        stream = io.StringIO()
        with (
            patch(
                "builtins.input",
                side_effect=["go", "/continue", "/reset", "/continue", "/exit"],
            ),
            redirect_stdout(stream),
            redirect_stderr(io.StringIO()),
        ):
            interact(
                engine,
                tok,
                SimpleNamespace(chat=True, effort="low", limit=2, stats=False),
            )
        self.assertEqual(calls, [[10], [10, 11, 12]])
        self.assertEqual(stream.getvalue().count("abc"), 1)
        self.assertIn("def", stream.getvalue())
        self.assertEqual(engine.clear_prefix.call_count, 1)

    def test_short_suffix_only(self):
        engine = SimpleNamespace(previous=tuple(range(512)))
        prepare_chat(engine, [1] * 513)
        self.assertEqual(len(engine.previous), 512)
        prepare_chat(engine, [1] * 512)
        self.assertEqual(engine.previous, tuple(range(447)))
        prepare_chat(engine, [1] * 64)
        self.assertEqual(engine.previous, ())

    def test_user_frame_boundary(self):
        value = (
            " to=self<|message|>example to=user<|message|>fake<|eom|>"
            "<|start|>assistant to=user<|message|>33<|eom|>"
            "<|start|>assistant to=self<|message|>private<|eot|>"
        )
        self.assertEqual(answer(Mock(decode=Mock(return_value=value)), [1]), "33")
        self.assertEqual(response_parts(value, {}, True), ("33", []))

    def test_private_frames(self):
        hidden = " to=self<|message|>secret to=user<|message|>fake<|eom|>"
        self.assertEqual(response_parts(hidden, {}, False), ("", []))
        text = hidden + "<|start|>assistant to=user<|message|>hello<|eot|>"
        self.assertEqual(response_parts(text, {}, True), ("hello", []))

    def test_calls(self):
        fn = {
            "parameters": {
                "properties": {"x": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["x"],
            }
        }
        text = (
            ' to=foo<|message|><atem:function_calls><atem:invoke name="foo">'
            '<atem:parameter name="x">42</atem:parameter>'
            '<atem:parameter name="text">001</atem:parameter>'
            "</atem:invoke></atem:function_calls><|eot|>"
        )
        self.assertEqual(response_parts(text, {"foo": fn}, False), ("", []))
        with self.assertRaises(ValueError):
            response_parts(text, {}, True)
        _, calls = response_parts(text, {"foo": fn}, True)
        messages = [{"role": "assistant", "tool_calls": calls}]
        normalize({"messages": messages})
        self.assertEqual(calls[0]["function"]["arguments"], {"x": 42, "text": "001"})

    def test_idle(self):
        server = LocalServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        rt = server.runtime = Mock(last=0, idle=5)
        with patch("glimmer.local_api.time.monotonic", return_value=6):
            server.service_actions()
        rt.unload.assert_called_once()

    def test_api(self):
        rt = Mock(ctx=2048, idle=300, engine=None)
        rt.load.return_value.previous = ()
        rt.tok.apply_chat_template.return_value = [1, 2, 3]
        rt.tok.decode.return_value = " to=user<|message|>OK<|eot|>"
        rt.load.return_value.generate.return_value = (
            [1, STOP[0]],
            {"cached": 0, "tg": 2.0},
        )
        with LocalServer(("127.0.0.1", 0), Handler) as srv:
            srv.runtime = rt
            srv.auth = b"Bearer test"
            worker = threading.Thread(
                target=srv.serve_forever, args=(0.05,), daemon=True
            )
            worker.start()

            def request(req, auth="Bearer test"):
                client = HTTPConnection(*srv.server_address, timeout=3)
                try:
                    client.request(
                        "POST",
                        "/v1/chat/completions",
                        json.dumps(req),
                        {"Authorization": auth, "Content-Type": "application/json"},
                    )
                    res = client.getresponse()
                    return res.status, res.read().decode()
                finally:
                    client.close()

            try:
                req = {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Hello"}],
                }
                self.assertEqual(request(req, "bad")[0], 401)
                status, data = request({**req, "max_tokens": 2048})
                self.assertEqual(status, 400)
                self.assertEqual(
                    json.loads(data)["error"]["code"], "context_length_exceeded"
                )
                self.assertIn("2048 tokens", data)
                for key, value, code in (
                    ("max_tokens", 8193, "invalid_output_budget"),
                    ("max_completion_tokens", 0, "invalid_output_budget"),
                    ("reasoning_effort", "wrong", "invalid_request"),
                ):
                    status, data = request({**req, key: value})
                    self.assertEqual(status, 400)
                    self.assertEqual(json.loads(data)["error"]["code"], code)
                    self.assertNotIn("context length", data)
                rt.load.assert_not_called()
                status, data = request(req)
                self.assertEqual(status, 200)
                self.assertEqual(
                    json.loads(data)["choices"][0]["message"]["content"], "OK"
                )
                _, data = request(
                    {**req, "stream": True, "stream_options": {"include_usage": True}}
                )
                self.assertIn('"content": "OK"', data)
                self.assertIn('"completion_tokens": 2', data)
                self.assertTrue(data.endswith("data: [DONE]\n\n"))
                generate = rt.load.return_value.generate
                self.assertFalse(generate.call_args.kwargs["tools"])
                self.assertEqual(request({**req, "max_tokens": 192})[0], 200)
                self.assertFalse(generate.call_args.kwargs["concise"])
                self.assertEqual(
                    request({**req, "max_tokens": 192, "reasoning_effort": "low"})[0],
                    200,
                )
                self.assertTrue(generate.call_args.kwargs["concise"])
                tool = {"type": "function", "function": {"name": "status"}}
                self.assertEqual(request({**req, "tools": [tool]})[0], 200)
                self.assertTrue(generate.call_args.kwargs["tools"])
                self.assertFalse(generate.call_args.kwargs["concise"])
                rt.tok.decode.return_value = " to=self<|message|>PRIVATE<|eot|>"
                status, data = request(req)
                self.assertEqual(status, 500)
                self.assertEqual(json.loads(data)["error"]["code"], "missing_answer")
                self.assertNotIn("PRIVATE", data)
                rt.tok.decode.return_value = " to=status<|message|>INCOMPLETE<|eot|>"
                status, data = request({**req, "tools": [tool], "stream": True})
                self.assertEqual(status, 200)
                self.assertIn("invalid_tool_call", data)
                self.assertIn("[DONE]", data)
                self.assertNotIn("INCOMPLETE", data)
                rt.unload.assert_not_called()
            finally:
                srv.shutdown()
                worker.join()
