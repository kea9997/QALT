"""CPU-only regression checks for ATEM calls at the chat/stream boundary."""

import json
import unittest

from glimmer.local_api import InvalidToolCall, response_parts


def frame(fields):
    return (
        ' to=save<|message|><atem:function_calls><atem:invoke name="save">'
        + "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>' for k, v in fields)
        + "</atem:invoke></atem:function_calls><|eot|>"
    )


def parse(fields, schema):
    _, calls = response_parts(frame(fields), {"save": {"parameters": schema}}, True)
    return json.loads(calls[0]["function"]["arguments"])


class AgentToolsTests(unittest.TestCase):
    def test_strings_and_optional_types_round_trip(self):
        schema = {
            "properties": {
                "name": {"type": "string"},
                "count": {"type": ["integer", "null"]},
                "on": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
                "tag": {"type": ["string", "number"]},
            }
        }
        fields = [
            ("name", " 001 &amp; \n"),
            ("count", "0"),
            ("on", "false"),
            ("tag", "012"),
            ("extra", "false"),
        ]
        args = parse(fields, schema)
        self.assertEqual(args, {**dict(fields), "count": 0, "on": False})
        self.assertIs(args["on"], False)
        self.assertIsNone(parse([("count", "null")], schema)["count"])

    def test_mistyped_json_is_never_coerced(self):
        for kind, value in [
            ("boolean", "1"),
            ("integer", "false"),
            ("number", "true"),
            ("integer", "1.1"),
            ("number", '"1"'),
            ("null", "0"),
            ("array", "{}"),
            ("object", "[]"),
            ("object", '{"x":1,"x":2}'),
            ("number", "NaN"),
            ("number", "-Infinity"),
            ("array", "[1e999]"),
            ("array", r'["\ud800"]'),
            ("object", '{"partial":'),
        ]:
            with (
                self.subTest(kind=kind, value=value),
                self.assertRaises(InvalidToolCall),
            ):
                parse([("x", value)], {"properties": {"x": {"type": kind}}})

    def test_nested_required_enum_and_additional_properties(self):
        item = {
            "type": "object",
            "required": ["state"],
            "properties": {"state": {"enum": ["open", "closed"]}},
            "additionalProperties": False,
        }
        schema = {
            "properties": {"items": {"type": "array", "items": item}},
            "required": ["items"],
            "additionalProperties": False,
        }
        good = [("items", '[{"state":"open"}]')]
        self.assertEqual(parse(good, schema), {"items": [{"state": "open"}]})
        for fields in (
            [],
            good + [("x", "ok")],
            [("items", "[{}]")],
            [("items", '[{"state":"invalid"}]')],
            [("items", '[{"state":"open","x":0}]')],
        ):
            with self.subTest(fields=fields), self.assertRaises(InvalidToolCall):
                parse(fields, schema)

    def test_typed_additional_properties_and_json_boolean_equality(self):
        schema = {"additionalProperties": {"type": "number", "enum": [1, 2]}}
        self.assertEqual(parse([("n", "1.0")], schema), {"n": 1.0})
        with self.assertRaises(InvalidToolCall):
            parse(
                [("a", "[true]")],
                {"properties": {"a": {"type": "array", "const": [1]}}},
            )

    def test_incomplete_or_duplicate_parameters_never_dispatch(self):
        functions = {"save": {"parameters": {}}}
        text = frame([("name", "x"), ("other", "y")])
        for broken in (
            text.replace("</atem:parameter>", "", 1),
            text.replace('name="other"', 'name="name"'),
            text.split("</atem:invoke>")[0],
        ):
            self.assertEqual(response_parts(broken, functions, False), ("", []))
            with self.assertRaises(InvalidToolCall):
                response_parts(broken, functions, True)
        self.assertEqual(response_parts(text, functions, False), ("", []))
        self.assertEqual(len(response_parts(text, functions, True)[1]), 1)
