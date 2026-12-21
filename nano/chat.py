"""Tekken chat framing. Only the server inserts control tokens."""

import codecs
import json
import uuid


def dump(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


def content(value):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(p, dict)
        and p.get("type") == "text"
        and isinstance(p.get("text"), str)
        for p in value
    ):
        return "\n\n".join(p["text"] for p in value)
    raise ValueError("expected text content")


def arguments(value):
    obj = json.loads(value) if isinstance(value, str) else value
    if not isinstance(obj, dict):
        raise TypeError("function arguments must be a JSON object")
    return dump(obj)


def reasoning_effort(request):
    """Map OpenAI and template controls to Nano's low/high/max tiers."""
    template = request.get("chat_template_kwargs") or {}
    thinking = request.get("thinking")
    reasoning = request.get("reasoning")
    if not isinstance(template, dict):
        raise ValueError("expected a chat_template_kwargs object")
    if (
        request.get("enable_thinking") is False
        or template.get("enable_thinking") is False
        or thinking is False
        or reasoning is False
        or (isinstance(thinking, dict) and thinking.get("type") == "disabled")
        or (isinstance(reasoning, dict) and reasoning.get("enabled") is False)
    ):
        return "off"
    effort = (
        request.get("reasoning_effort")
        or (reasoning.get("effort") if isinstance(reasoning, dict) else None)
        or template.get("reasoning_effort")
        or "low"
    )
    key = str(effort).strip().lower()
    if key in ("none", "minimal", "off"):
        return "off"
    if key in ("low", "high", "max"):
        return key
    return {"medium": "high", "xhigh": "max", "ultra": "max"}.get(key, "low")


def encode(tok, request, context_length=131072):
    messages = request["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("expected a list of messages")
    choice = request.get("tool_choice") or "auto"
    if choice not in ("auto", "none"):
        raise ValueError("supported tool_choice values are auto and none")
    tools = [] if choice == "none" else request.get("tools") or []
    if not isinstance(tools, list):
        raise TypeError("tools must be an array")
    names = set()
    specs = []
    for tool in tools:
        f = tool["function"]
        name = f["name"]
        if (
            tool["type"] != "function"
            or not isinstance(name, str)
            or not name.strip()
            or name in names
        ):
            raise ValueError("expected unique function names")
        names.add(name)
        specs.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": f.get("description") or "",
                    "parameters": f.get("parameters") or {},
                },
            }
        )
    effort = reasoning_effort(request)
    settings = {
        "reasoning_effort": effort if effort in ("low", "high", "max") else "low"
    }
    fmt = request.get("response_format") or {}
    kind = fmt.get("type", "text")
    if kind == "json_object":
        settings["json_schema"] = {"type": "object"}
    elif kind == "json_schema":
        settings["json_schema"] = fmt["json_schema"]["schema"]
    elif kind != "text":
        raise ValueError("unsupported response_format")
    ids = [1]

    def put(text):
        ids.extend(tok.encode(text))

    def wrap(start, text):
        ids.append(start)
        put(text)
        ids.append(start + 1)

    first = True
    pending = []
    for i, msg in enumerate(messages):
        role = msg["role"]
        calls = msg.get("tool_calls") if role == "assistant" else None
        s = "" if calls and msg.get("content") is None else content(msg.get("content"))
        if pending and role != "tool":
            raise ValueError("missing tool result")
        if role in ("system", "developer"):
            wrap(17, s)
        elif role == "user":
            if first:
                first = False
                if specs:
                    wrap(5, dump(specs))
                wrap(36, dump(settings))
            if i and messages[i - 1]["role"] == "user":
                put("\n\n")
            else:
                ids.append(3)
            put(s)
            if i + 1 == len(messages) or messages[i + 1]["role"] != "user":
                ids.append(4)
        elif role == "assistant":
            put(s)
            for call in calls or []:
                f = call["function"]
                call_id = call["id"]
                if not isinstance(call_id, str) or not call_id or call_id in pending:
                    raise ValueError("expected unique tool call IDs")
                pending.append(call_id)
                ids.append(9)
                put(f["name"])
                ids.append(32)
                put(arguments(f.get("arguments", {})))
            ids.append(2)
        elif role == "tool":
            if not pending or pending.pop(0) != msg.get("tool_call_id"):
                raise ValueError("send tool results in call order with matching IDs")
            wrap(7, s)
        else:
            raise ValueError("unsupported message role")
        if len(ids) >= context_length:
            raise ValueError("context length exceeded")
    if first or pending or role not in ("user", "tool"):
        raise ValueError("expected a user message or complete tool results")
    return ids, names, kind


class Result:
    """Stream complete UTF-8, optionally return separate reasoning, publish calls only after EOS."""

    def __init__(self, tok, allowed, emit, *, trace=False):
        self.tok = tok
        self.allowed = allowed
        self.emit = emit
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.trace_decoder = codecs.getincrementaldecoder("utf-8")("replace") if trace else None
        self.trace_parts = []
        self.hidden = False
        self.reasoning = 0
        self.parts = []
        self.pending = []

    def _trace(self, data, final=False):
        if self.trace_decoder is None:
            return
        text = self.trace_decoder.decode(data, final=final)
        if final:
            self.trace_decoder.reset()
        if text:
            self.trace_parts.append(text)
            self.emit({"reasoning_content": text})

    def add(self, t):
        # Tekken control IDs delimit reasoning. Never parse user-visible text as tags.
        if t == 34:
            self.hidden = True
            self.reasoning += 1
        elif self.hidden:
            self.reasoning += 1
            if t == 35:
                self._trace(b"", final=True)
                self.hidden = False
            elif t != 2 and self.trace_decoder is not None:
                self._trace(self.tok.raw[t])
        elif t == 9:
            self.pending.append([])
        elif t not in (2, 35):
            if self.pending:
                self.pending[-1].append(t)
            else:
                self.write(self.decoder.decode(self.tok.raw[t]))

    def write(self, s):
        if s:
            self.parts.append(s)
            self.emit({"content": s})

    def finish(self, ended, kind):
        if self.hidden:
            self._trace(b"", final=True)
        self.write(self.decoder.decode(b"", final=True))
        calls = []
        if ended:
            for ids in self.pending:
                if 32 not in ids:
                    raise ValueError("missing function arguments")
                pos = ids.index(32)
                name = self.tok.decode(ids[:pos]).strip()
                if name not in self.allowed:
                    raise ValueError("unregistered function requested")
                args = arguments(self.tok.decode(ids[pos + 1 :]).strip() or "{}")
                calls.append(
                    {
                        "id": "call_" + uuid.uuid4().hex[:24],
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                    }
                )
        answer = "".join(self.parts)
        message = {"role": "assistant", "content": answer or None}
        if self.trace_parts:
            message["reasoning_content"] = "".join(self.trace_parts)
        if calls:
            message["tool_calls"] = calls
            self.emit({"tool_calls": [dict(index=i, **c) for i, c in enumerate(calls)]})
        elif ended and kind != "text":
            obj = json.loads(answer)
            if kind == "json_object" and not isinstance(obj, dict):
                raise ValueError("model returned a non-object")
        return message, ("tool_calls" if calls else "stop") if ended else "length"
