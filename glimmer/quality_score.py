"""Grade public answers, never run generated source in the Python runtime."""

import ast
import operator
import re

from .agent_tools import load_unique_json

BIN = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
CMP = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Not: operator.not_}
FUNCS = {"abs": abs, "min": min, "max": max, "int": int}


def require(ok):
    if not ok:
        raise ValueError("Unsupported expression")


def expression(src):
    """Validate the entire AST including unreachable branches before evaluation."""
    require(len(src) <= 2048)
    fence = re.fullmatch(r"```(?:python|py)?\s*\n(.*?)\n```", src, re.DOTALL)
    if fence:
        src = fence[1]
    tree = ast.parse(src.strip())
    require(len(list(ast.walk(tree))) <= 96)
    (fn,) = tree.body
    require(
        isinstance(fn, ast.FunctionDef) and fn.name == "f" and not fn.decorator_list
    )
    args = fn.args
    require(
        not (
            args.posonlyargs
            or args.vararg
            or args.kwarg
            or args.kwonlyargs
            or args.defaults
            or getattr(fn, "type_params", None)
        )
    )
    require([a.arg for a in args.args] == ["x", "y"])
    for ann in [fn.returns, *(a.annotation for a in args.args)]:
        require(ann is None or isinstance(ann, ast.Name) and ann.id == "int")
    (result,) = fn.body
    require(isinstance(result, ast.Return))

    def check(node):
        if isinstance(node, ast.Constant):
            require(type(node.value) in (bool, int) and node.value.bit_length() <= 32)
        elif isinstance(node, ast.Name):
            require(node.id in ("x", "y"))
        elif isinstance(node, ast.BinOp):
            require(type(node.op) in BIN)
            check(node.left)
            check(node.right)
        elif isinstance(node, ast.UnaryOp):
            require(type(node.op) in UNARY)
            check(node.operand)
        elif isinstance(node, ast.IfExp):
            for n in (node.test, node.body, node.orelse):
                check(n)
        elif isinstance(node, ast.Compare):
            require(all(type(op) in CMP for op in node.ops))
            for n in [node.left, *node.comparators]:
                check(n)
        elif isinstance(node, ast.BoolOp):
            require(isinstance(node.op, (ast.And, ast.Or)))
            for n in node.values:
                check(n)
        elif isinstance(node, ast.Call):
            require(
                isinstance(node.func, ast.Name)
                and node.func.id in FUNCS
                and not node.keywords
            )
            require(
                2 <= len(node.args) <= 8
                if node.func.id in ("min", "max")
                else len(node.args) == 1
            )
            for n in node.args:
                check(n)
        else:
            raise TypeError("Unsupported syntax")

    check(result.value)
    return result.value


def calculate(node, x, y):
    def sub(n):
        return calculate(n, x, y)

    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return x if node.id == "x" else y
    if isinstance(node, ast.IfExp):
        return sub(node.body if sub(node.test) else node.orelse)
    if isinstance(node, ast.Compare):
        a = sub(node.left)
        for op, item in zip(node.ops, node.comparators, strict=True):
            b = sub(item)
            if not CMP[type(op)](a, b):
                return False
            a = b
        return True
    if isinstance(node, ast.BoolOp):
        v = False
        for item in node.values:
            v = sub(item)
            if bool(v) == isinstance(node.op, ast.Or):
                break
        return v
    if isinstance(node, ast.BinOp):
        a, b = sub(node.left), sub(node.right)
        if isinstance(node.op, ast.Pow):
            require(0 <= b <= 8)
        v = BIN[type(node.op)](a, b)
    elif isinstance(node, ast.UnaryOp):
        v = UNARY[type(node.op)](sub(node.operand))
    elif isinstance(node, ast.Call):
        v = FUNCS[node.func.id](*(sub(n) for n in node.args))
    else:
        raise TypeError("Unsupported node")
    require(type(v) in (int, bool) and v.bit_length() <= 128)
    return v


def same(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            same(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(
            same(a, e) for a, e in zip(actual, expected)
        )
    return actual == expected


def grade(case, row):
    """Return one mutually exclusive verdict. Never award partial or truncated output."""
    if not row["stop"]:
        return "no_stop"
    if row.get("malformed"):
        return "malformed"
    text = row["answer"].strip()
    calls = row["calls"]
    if case.group == "tool":
        if text or len(calls) != 1:
            return "call_count_or_text"
        if calls[0][0] != case.expected[0]:
            return "function"
        return "pass" if same(calls[0][1], case.expected[1]) else "arguments"
    if calls:
        return "unexpected_call"
    if not text:
        return "empty"
    if case.group == "code":
        try:
            node = expression(text)
        except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
            return "syntax_or_subset"
        try:
            for x, y, want in case.expected:
                if not same(calculate(node, x, y), want):
                    return "wrong_result"
        except (ArithmeticError, ValueError, TypeError, RecursionError):
            return "expression_error"
        return "pass"
    if case.group == "json":
        try:
            answer = load_unique_json(text)
        except (ValueError, RecursionError):
            return "invalid_json"
        return "pass" if same(answer, case.expected) else "json_value_or_type"
    if case.group == "math":
        if not re.fullmatch(r"[+-]?[0-9]{1,32}", text):
            return "integer_format"
        return "pass" if int(text) == case.expected else "wrong_number"
    return "pass" if text == case.expected else "wrong_value"
