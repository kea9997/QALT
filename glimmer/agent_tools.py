"""Decode ATEM parameter text using the declared JSON types.

This handles common tool schemas locally. References and other advanced JSON
Schema features remain the responsibility of the tool provider.
"""

import json


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def load_unique_json(data):
    """Reject ambiguous names in request envelopes and nested tool objects."""
    return json.loads(data, object_pairs_hook=_unique_object)


def _types(schema):
    if not isinstance(schema, dict):
        return ()
    kind = schema.get("type")
    if isinstance(kind, str):
        return (kind,)
    if isinstance(kind, list):
        return tuple(kind)
    # Pydantic often represents nullable fields as a union with null.
    for keyword in ("anyOf", "oneOf"):
        branches = schema.get(keyword)
        if isinstance(branches, list):
            types = [_types(part) for part in branches]
            if all(types):
                return tuple(t for branch in types for t in branch)
    return ()


def _kind(value):
    if isinstance(value, float):
        return "integer" if value.is_integer() else "number"
    return {
        str: "string",
        bool: "boolean",
        int: "integer",
        list: "array",
        dict: "object",
        type(None): "null",
    }[type(value)]


def _same(a, b):
    # Python compares True equal to 1, even inside lists and objects.
    if _kind(a) != _kind(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _field(schema, key):
    props = schema.get("properties") or {}
    if not isinstance(props, dict):
        raise TypeError("Expected property definitions")
    if key in props:
        return props[key]
    # A pattern may explicitly permit a key absent from properties.
    if schema.get("patternProperties"):
        return {}
    return schema.get("additionalProperties", {})


def _validate(value, schema):
    if schema is False:
        raise ValueError("Disallowed argument")
    if not isinstance(schema, dict):
        return
    types = _types(schema)
    kind = _kind(value)
    if types and kind not in types and not (kind == "integer" and "number" in types):
        raise ValueError("Incorrect JSON type")
    if "enum" in schema and not any(_same(value, v) for v in schema["enum"]):
        raise ValueError("Unexpected enum value")
    if "const" in schema and not _same(value, schema["const"]):
        raise ValueError("Unexpected constant")
    if isinstance(value, dict):
        if any(key not in value for key in schema.get("required", ())):
            raise ValueError("Missing argument")
        for key, child in value.items():
            _validate(child, _field(schema, key))
    elif isinstance(value, list) and not schema.get("prefixItems"):
        items = schema.get("items")
        if isinstance(items, (dict, bool)):
            for child in value:
                _validate(child, items)


def parse_arguments(raw, schema):
    """Preserve literal ATEM strings, including whitespace and JSON-like text."""
    if not isinstance(schema, dict):
        raise TypeError("Expected object schema")
    args = {}
    for key, text in raw.items():
        types = _types(_field(schema, key))
        if types and "string" not in types:
            args[key] = load_unique_json(text)
        else:
            args[key] = text
    _validate(args, schema)
    return args
