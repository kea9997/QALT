"""Local OpenAI chat adapter for the single-GPU Glimmer backend."""

import argparse
import html
import json
import os
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

from jinja2 import TemplateError

from .host_prefix import EditCheckpoints, HostPrefix
from .nvfp4 import ASSISTANT, DEFAULT, STOP, DecodeOptions, Engine
from .nvfp4_chat import TextTokenizer, prepare_chat, prepare_request, ui
from .reasoning import DEFAULT_LIMIT, resolve_effort

MODEL = "muse-glimmer-1.5-30b-nvfp4"
MAX_BODY = 8 << 20
FRAME = re.compile(r"^ ?to=([^<>\s]+)<\|message\|>(.*)$", re.DOTALL)
CALL = re.compile(
    r'\s*<atem:function_calls>\s*<atem:invoke name="([^"]+)">\s*(.*?)\s*</atem:invoke>\s*</atem:function_calls>\s*',
    re.DOTALL,
)
PARAM = re.compile(
    r'\s*<atem:parameter name="([^"]+)">(.*?)</atem:parameter>\s*', re.DOTALL
)


class InvalidToolCall(ValueError):
    """Generated call did not match the declared tool schema."""


class MissingAnswer(ValueError):
    """Generation ended without a user frame or a tool call."""


class InvalidOutputLimit(ValueError):
    pass


def api_error(code, message, kind="invalid_request_error"):
    return {"error": {"type": kind, "code": code, "message": message}}


def generation_error(exc):
    # Hermes treats phrases such as "token limit" as an input overflow, even
    # inside a streamed API error. Never reflect model text or raw exceptions.
    if isinstance(exc, InvalidToolCall):
        code, detail = (
            "invalid_tool_call",
            "The model returned a malformed or undeclared tool call.",
        )
    elif isinstance(exc, MissingAnswer):
        code, detail = (
            "missing_answer",
            "The model stopped without a final response or tool call.",
        )
    elif isinstance(exc, MemoryError):
        code, detail = "allocation_failed", "The engine could not allocate memory."
    elif isinstance(exc, ValueError):
        code, detail = "invalid_generation", "The engine produced an invalid result."
    else:
        code, detail = "engine_error", "An inference engine operation failed."
    return api_error(code, f"QALT [{code}] {detail}", "server_error")


def unpack_call(name, body, functions):
    """Accept one complete ATEM call addressed to a declared function."""
    match = CALL.fullmatch(body)
    if not match or html.unescape(match[1]) != name or name not in functions:
        raise InvalidToolCall("Invalid or undeclared tool call")
    schema = functions[name].get("parameters") or {}
    props = schema.get("properties") or {}
    args = {}
    rest = match[2]
    while rest:
        field = PARAM.match(rest)
        if not field:
            raise InvalidToolCall("Invalid tool parameter")
        key, value = html.unescape(field[1]), field[2]
        if key in args:
            raise InvalidToolCall("Duplicate tool parameter")
        kind = props.get(key, {}).get("type")
        if kind in ("integer", "number", "boolean", "array", "object", "null"):
            try:
                value = json.loads(value)
            except (ValueError, RecursionError) as exc:
                raise InvalidToolCall("Invalid typed tool parameter") from exc
        args[key] = value
        rest = rest[field.end() :]
    if not all(k in args for k in schema.get("required", ())):
        raise InvalidToolCall("Missing tool argument")
    return {
        "id": "call_" + secrets.token_hex(10),
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)},
    }


def response_parts(text, functions, complete):
    """Ignore private and intermediate frames. Never expose a partial tool call."""
    calls = []
    visible = ""
    for frame in text.split("<|eom|>"):
        frame = frame.removeprefix("<|start|>assistant")
        frame = frame.split("<|eot|>", 1)[0].split("<|endoftext|>", 1)[0]
        match = FRAME.match(frame)
        if not match:
            continue
        name, body = match.groups()
        if name == "user":
            visible = body.strip().rstrip("\ufffd")
            break
        elif complete and name not in ("self", "commentary"):
            calls.append(unpack_call(name, body, functions))
    return visible, calls


class StreamText:
    """Decode appended Muse byte-level tokens, retaining incomplete UTF-8 tails."""

    def __init__(self, tok):
        self.tok = tok
        self.offset = 0
        self.text = ""

    def visible(self, ids):
        piece = self.tok.decode(ids[self.offset :])
        if piece.endswith("\ufffd"):
            # Never commit a partial code point. Final decoding still uses all IDs.
            return None
        self.offset = len(ids)
        self.text += piece
        if "to=user<|message|>" not in self.text:
            return None
        return response_parts(self.text, {}, False)[0]


def normalize(request):
    if not isinstance(request, dict) or request.get("model", MODEL) != MODEL:
        raise ValueError("Invalid model")
    if not isinstance(request.get("stream", False), bool) or not isinstance(
        request.get("stream_options") or {}, dict
    ):
        raise TypeError("Invalid stream options")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected messages")
    for m in messages:
        if not isinstance(m, dict) or m.get("role") not in (
            "user",
            "assistant",
            "system",
            "developer",
            "tool",
        ):
            raise ValueError("Invalid chat role")
        body = m.get("content")
        if isinstance(body, list):
            if any(
                p.get("type") not in ("text", "input_text", "output_text") for p in body
            ):
                raise ValueError("Only text content is supported")
        elif body is not None and not isinstance(body, str):
            raise ValueError("Invalid message content")
        for call in m.get("tool_calls") or ():
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = json.loads(fn["arguments"])
            if not isinstance(fn["arguments"], dict):
                raise TypeError("Tool arguments must be objects")
    tools = request.get("tools") or []
    choice = request.get("tool_choice", "auto")
    if choice == "none":
        tools = []
    elif choice != "auto":
        raise ValueError("Only auto and none tool choice are supported")
    functions = {
        t["function"]["name"]: t["function"] for t in tools if t["type"] == "function"
    }
    if len(functions) != len(tools):
        raise ValueError("Expected distinct function tools")
    limit = request.get("max_completion_tokens")
    if limit is None:
        limit = request.get("max_tokens", DEFAULT_LIMIT)
    effort, _ = resolve_effort(request)
    if type(limit) is not int or not 1 <= limit <= DEFAULT_LIMIT:
        raise InvalidOutputLimit("Invalid output budget")
    if request.get("n", 1) != 1 or request.get("stop"):
        raise ValueError("Only one completion and model stop tokens are supported")
    # Hermes can request a 10k summary plus a 4k log on an 8k endpoint.
    # Only adjust the explicit compression template, never conversation text.
    if (
        request.get("qalt_task") == "compression"
        and not tools
        and messages[0]["role"] == "system"
        and isinstance(messages[0].get("content"), str)
    ):
        target = max(1, limit // 2)
        template = re.sub(
            r"Target ~([0-9]{1,7}) tokens\. Be CONCRETE",
            lambda m: f"Target ~{min(int(m[1]), target)} tokens. Be CONCRETE",
            messages[0]["content"],
            count=1,
        )
        messages = [{**messages[0], "content": template}, *messages[1:]]
    return messages, tools, functions, limit, effort


class Runtime:
    def __init__(
        self,
        ctx,
        idle,
        *,
        number_grammar=True,
        answer_budget=True,
        concise=True,
        host_prefix=True,
        legacy_decode=False,
    ):
        self.legacy_decode = legacy_decode
        self.host_prefix = host_prefix
        self.concise = concise and answer_budget
        self.answer_budget = answer_budget
        self.number_grammar = number_grammar
        self.ctx = ctx
        self.idle = idle
        self.engine = None
        self.on_unload = None
        self.last = 0
        self.tok = TextTokenizer(DEFAULT)

    def load(self):
        if self.engine is None:
            print("loading the model", flush=True)
            self.engine = Engine(
                DEFAULT,
                self.ctx,
                None,
                True,
                ASSISTANT,
                number_grammar=self.number_grammar,
                answer_budget=self.answer_budget,
            )
            if self.legacy_decode:
                self.engine.decode_options = DecodeOptions()
            if self.host_prefix:
                self.engine.host_prefix = HostPrefix()
                self.engine.edit_cache = EditCheckpoints()
            print("weights  loaded", flush=True)
        return self.engine

    def unload(self):
        if self.engine is not None:
            self.engine.clear_prefix()
            self.engine.g.close()
            self.engine = None
            if self.on_unload:
                self.on_unload()
            print("model unloaded", flush=True)


class LocalServer(HTTPServer):
    # One owner thread for the CUDA context and its prefix cache.
    dashboard = None

    def get_request(self):
        client, addr = super().get_request()
        client.settimeout(20)
        return client, addr

    def service_actions(self):
        rt = self.runtime
        if self.dashboard:
            self.dashboard.poll()
            self.dashboard.telemetry.performance.flush()
        if rt.idle and rt.engine is not None and time.monotonic() - rt.last >= rt.idle:
            rt.unload()
            if self.dashboard:
                self.dashboard.sync()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    source = "openai"

    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        raw = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def authorized(self):
        if self.headers.get("Origin") or not secrets.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.auth
        ):
            self.reply(401, {"error": {"message": "Local authorization required"}})
            return False
        return True

    def do_GET(self):
        if not self.authorized():
            return
        if self.path != "/v1/models":
            return self.reply(404, {"error": {"message": "Unknown route"}})
        self.reply(
            200,
            {
                "object": "list",
                "data": [{"id": MODEL, "object": "model", "owned_by": "qalt"}],
            },
        )

    def event(self, payload):
        data = (
            json.dumps(payload, ensure_ascii=False) if payload is not None else "[DONE]"
        )
        self.wfile.write(("data: " + data + "\n\n").encode())
        self.wfile.flush()

    def do_POST(self):
        if not self.authorized():
            return
        if self.path != "/v1/chat/completions":
            return self.reply(404, {"error": {"message": "Unknown route"}})
        try:
            req = self.read_json()
        except (ValueError, RecursionError):
            return self.reply(400, {"error": {"message": "Invalid JSON"}})
        self.chat(req)

    def read_json(self):
        size = int(self.headers.get("Content-Length", "0"))
        if (
            not 0 < size <= MAX_BODY
            or self.headers.get_content_type() != "application/json"
            or "Transfer-Encoding" in self.headers
            or len(self.headers.get_all("Content-Length")) != 1
        ):
            raise ValueError("Expected JSON")
        return json.loads(self.rfile.read(size))

    def chat(self, req):
        self.streaming = False
        rt = self.server.runtime
        self.monitor = self.server.dashboard
        try:
            messages, tools, functions, limit, effort = normalize(req)
            ids, short = prepare_request(
                rt.tok,
                messages,
                effort,
                limit,
                tools=tools or None,
                concise=rt.concise,
                ctx=rt.ctx,
            )
            if len(ids) >= rt.ctx:
                return self.context_error(rt.ctx, len(ids), limit)
            if (
                req.get("max_completion_tokens") is None
                and req.get("max_tokens") is None
            ):
                limit = min(limit, rt.ctx - len(ids))
            if len(ids) + limit > rt.ctx:
                return self.context_error(rt.ctx, len(ids), limit)
        except InvalidOutputLimit:
            return self.reply(
                400,
                api_error(
                    "invalid_output_budget",
                    f"QALT output budget must be an integer from 1 to {DEFAULT_LIMIT}.",
                ),
            )
        except (
            KeyError,
            ValueError,
            TypeError,
            AttributeError,
            TemplateError,
            RecursionError,
        ):
            return self.reply(
                400,
                api_error(
                    "invalid_request",
                    "Invalid QALT messages, tool schema or generation settings.",
                ),
            )
        try:
            self.complete(rt, ids, functions, limit, req, short)
        except (
            BrokenPipeError,
            ConnectionResetError,
            TimeoutError,
            ConnectionAbortedError,
        ):
            if rt.engine:
                rt.engine.clear_prefix()
        except (MemoryError, RuntimeError, ValueError, OSError) as exc:
            error = generation_error(exc)
            print(
                f"generation error={error['error']['code']} exception={type(exc).__name__} prompt={len(ids)} budget={limit} ctx={rt.ctx} stream={int(self.streaming)}",
                file=sys.stderr,
                flush=True,
            )
            if not isinstance(exc, ValueError):
                rt.unload()
            if self.streaming:
                self.event(error)
                self.event(None)
            else:
                self.reply(500, error)
        finally:
            rt.last = time.monotonic()
            if self.monitor:
                self.monitor.sync()

    def context_error(self, ctx, prompt, limit):
        return self.reply(
            400,
            api_error(
                "context_length_exceeded",
                f"This model's maximum context length is {ctx} tokens. "
                f"The request uses {prompt} prompt tokens and {limit} requested output tokens.",
            ),
        )

    def complete(self, rt, ids, functions, limit, req, short):
        base = {
            "id": "chatcmpl-" + secrets.token_hex(12),
            "created": int(time.time()),
            "model": MODEL,
        }

        def chunk(delta, finish=None):
            self.event(
                {
                    **base,
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
            )

        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.streaming = True
            chunk({"role": "assistant", "content": ""})
        if self.monitor and rt.engine is None:
            self.monitor.transition("loading")
        engine = rt.load()
        prepare_chat(engine, ids)
        if self.monitor:
            self.monitor.begin(self.source, len(ids), *resolve_effort(req))
        sent = ""
        decoder = StreamText(rt.tok)
        checked = last = time.monotonic()

        def update(out):
            nonlocal sent, checked, last
            if self.monitor:
                self.monitor.progress(len(out))
            if not self.streaming:
                return
            now = time.monotonic()
            if now - checked < 0.05:
                return
            checked = now
            text = decoder.visible(out)
            if text and text.startswith(sent) and len(text) > len(sent):
                chunk({"content": text[len(sent) :]})
                sent = text
            elif now - last > 4:
                self.wfile.write(b": working\n\n")
            else:
                return
            last = now

        print("s1 read", flush=True)
        out, stats = engine.generate(
            ids,
            limit,
            on_tokens=update,
            on_prefix=self.monitor.prefix if self.monitor else None,
            reuse=True,
            tools=bool(functions),
            concise=short,
        )
        done = out[-1] in STOP
        text, calls = response_parts(rt.tok.decode(out), functions, done)
        if done and not text and not calls:
            raise MissingAnswer("Missing user response")
        if not done and not text:
            text = ui(
                "생성 한도에 도달했습니다. 출력 토큰 한도를 늘리거나 요청을 나눠 주세요.",
                "Output limit reached. Increase the token budget or split the request.",
            )
        reason = "tool_calls" if calls else ("stop" if done else "length")
        if self.monitor:
            metrics = self.monitor.finish(stats, reason, len(calls))
        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": len(out),
            "total_tokens": len(ids) + len(out),
            "prompt_tokens_details": {"cached_tokens": stats["cached"]},
        }
        print(
            f"s1 done pp={len(ids)}/{stats['cached']}c tg={len(out)} {stats['tg']}t/s finish={reason} calls={len(calls)}",
            flush=True,
        )
        if self.streaming:
            if text.startswith(sent) and len(text) > len(sent):
                chunk({"content": text[len(sent) :]})
            if calls:
                chunk({"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]})
            chunk({}, reason)
            if (req.get("stream_options") or {}).get("include_usage"):
                self.event(
                    {
                        **base,
                        "object": "chat.completion.chunk",
                        "choices": [],
                        "usage": usage,
                        **({"metrics": metrics} if self.source == "web" else {}),
                    }
                )
            self.event(None)
        else:
            message = {"role": "assistant", "content": text or None}
            if calls:
                message["tool_calls"] = calls
            self.reply(
                200,
                {
                    **base,
                    "object": "chat.completion",
                    "usage": usage,
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": reason}
                    ],
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument("--idle", type=int, default=300)
    parser.add_argument(
        "--no-host-prefix",
        action="store_true",
        help="Disable the interrupted-context RAM backup and local edit checkpoints",
    )
    parser.add_argument(
        "--dashboard-history",
        metavar="FILE",
        help="Write a performance snapshot for the current model load only",
    )
    parser.add_argument(
        "--dashboard-port", type=int, help="Serve the QALT console on loopback"
    )
    parser.add_argument(
        "--dashboard-tailnet",
        type=int,
        metavar="PORT",
        help="Dedicated loopback upstream for Tailscale Serve HTTPS, node owner only",
    )
    parser.add_argument("--exit-on-stdin-close", action="store_true")
    parser.add_argument(
        "--legacy-decode",
        action="store_true",
        help="Use the previous fixed-width decoder and original draft and attention kernels",
    )
    parser.add_argument(
        "--no-concise",
        action="store_true",
        help="Disable the short-answer system instruction for low-effort single turns",
    )
    parser.add_argument(
        "--no-answer-budget",
        action="store_true",
        help="Let reasoning consume the full output budget",
    )
    parser.add_argument(
        "--no-number-grammar",
        action="store_true",
        help="Disable the final answer constraint for explicit number-only requests",
    )
    args = parser.parse_args()
    if (args.dashboard_tailnet or args.dashboard_history) and not args.dashboard_port:
        parser.error("Dashboard options require --dashboard-port")
    key = os.environ.pop("QALT_API_KEY", "")
    if len(key) < 24 or not key.isascii() or args.idle < 1:
        parser.error(
            "Set QALT_API_KEY to a random ASCII token of at least 24 characters and --idle to a positive value"
        )
    with LocalServer(("127.0.0.1", args.port), Handler) as server:
        server.auth = ("Bearer " + key).encode()
        server.runtime = Runtime(
            262144,
            args.idle,
            number_grammar=not args.no_number_grammar,
            answer_budget=not args.no_answer_budget,
            concise=not args.no_concise,
            host_prefix=not args.no_host_prefix,
            legacy_decode=args.legacy_decode,
        )
        if args.dashboard_port:
            from .dashboard import Dashboard

            server.dashboard = Dashboard(
                server.runtime,
                MODEL,
                DEFAULT,
                Handler,
                args.dashboard_port,
                args.dashboard_tailnet,
                args.dashboard_history,
            )
            server.dashboard.start()
        if args.exit_on_stdin_close:

            def watch():
                sys.stdin.buffer.read()
                server.shutdown()

            threading.Thread(target=watch, daemon=True).start()
        print("QALT local server ready", flush=True)
        try:
            server.serve_forever(poll_interval=0.05 if server.dashboard else 0.5)
        except KeyboardInterrupt:
            pass
        finally:
            if server.dashboard:
                server.dashboard.close()
            server.runtime.unload()


if __name__ == "__main__":
    main()
