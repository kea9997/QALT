"""Local OpenAI chat adapter for the single-GPU Glimmer backend."""

import argparse
import html
import ipaddress
import json
import os
import queue
import re
import secrets
import subprocess
import sys
import threading
import time
from collections import deque
from concurrent.futures import CancelledError, Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from jinja2 import TemplateError

from . import __version__
from .agent_tools import load_unique_json, parse_arguments
from .apply_ko_dflash2 import INT4_ASSISTANT, resolve_int4_assistant
from .block_kv import BlockKvConfig, BlockKvStore
from .guards import NonFiniteLogits, StopSequenceFilter
from .host_prefix import EditCheckpoints, HostPrefix
from .nvfp4 import (
    ASSISTANT,  # noqa: F401 - preserve public re-export
    DEFAULT,
    KO_ASSISTANT,
    STOP,
    VOCAB,
    DecodeOptions,
    Engine,
    Sampler,
    resolve_assistant,
)
from .nvfp4_chat import TextTokenizer, prepare_chat, prepare_request, ui
from .performance import live_lanes
from .reasoning import DEFAULT_LIMIT, MAX_LIMIT, resolve_effort
from .selective_prefill import SelectivePrefillConfig
from .smart_unload import (
    SmartUnloadConfig,
    SmartUnloadMonitor,
    default_smart_unload_enabled,
    parse_preempt_apps,
)
from .vision import extract_image_url, extract_image_urls, preprocess_images
from .warm_sleep import (
    WarmSnapshot,
    available_ram_mib,
    default_warm_sleep_enabled,
)

MODEL = "muse-glimmer-1.5-30b-nvfp4"
INT4_MODEL = "muse-glimmer-1.5-30b-int4"
INT4_DEFAULT = Path.home() / ".local/share/muse-glimmer-15/models/INT4"
VERSION = __version__
MAX_BODY = 32 << 20
_TEXT_PART_TYPES = ("text", "input_text", "output_text")
_IMAGE_PART_TYPES = ("image_url", "input_image", "image")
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
    elif isinstance(exc, NonFiniteLogits):
        code, detail = (
            "non_finite_logits",
            "The inference engine detected non-finite logits and aborted safely.",
        )
    elif isinstance(exc, MemoryError):
        code, detail = "allocation_failed", "The engine could not allocate memory."
    elif isinstance(exc, ValueError):
        code, detail = "invalid_generation", "The engine produced an invalid result."
    else:
        code, detail = "engine_error", "An inference engine operation failed."
    return api_error(code, f"QALT [{code}] {detail}", "server_error")


_SEARCH_TOOLS = ("grep", "glob", "search_files")
_RECOVERABLE_TOOLS = (*_SEARCH_TOOLS, "todo_write")
_IDEMPOTENT_TOOLS = frozenset(
    {
        "web_fetch",
        "web_search",
        "read",
        "grep",
        "glob",
        "search_files",
        "list_dir",
        "todo_write",
    }
)


def tool_call_signature(calls):
    """Canonical hashable signature for one assistant turn's tool calls."""
    items = []
    for call in calls or ():
        fn = call.get("function") or {}
        name = str(fn.get("name") or "")
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            canon = json.dumps(raw_args, ensure_ascii=False, sort_keys=True)
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args)
                canon = json.dumps(parsed, ensure_ascii=False, sort_keys=True)
            except (ValueError, TypeError, RecursionError):
                canon = raw_args.strip()
        else:
            canon = str(raw_args)
        items.append((name, canon))
    return tuple(sorted(items))


def recent_turn_tool_signatures(messages):
    """Collect assistant tool-call signatures since the most recent user message."""
    sigs = []
    for msg in reversed(messages or ()):
        role = msg.get("role")
        if role == "user":
            break
        if role == "assistant" and msg.get("tool_calls"):
            sigs.append(tool_call_signature(msg["tool_calls"]))
    sigs.reverse()
    return sigs


def is_cross_turn_tool_loop(messages, calls):
    """Detect repeated identical or period-2 alternating tool-call batches across turns."""
    if not calls:
        return False
    cur_sig = tool_call_signature(calls)
    if not cur_sig:
        return False
    seq = [*recent_turn_tool_signatures(messages), cur_sig]
    tail_same = 0
    for sig in reversed(seq):
        if sig == cur_sig:
            tail_same += 1
        else:
            break
    if all(name in _IDEMPOTENT_TOOLS for name, _ in cur_sig):
        if tail_same >= 2:
            return True
    elif tail_same >= 3:
        return True
    return (
        len(seq) >= 4
        and seq[-1] == seq[-3]
        and seq[-2] == seq[-4]
        and seq[-1] != seq[-2]
    )


def resolve_tool_name(name, functions):
    """Map a declared tool name or Glimmer's doubled name (tool.tool) to its key."""
    if name in functions:
        return name
    # Glimmer can repeat a tool name in both ATEM addresses (e.g.
    # terminal.terminal). Never strip arbitrary namespaces or rewrite args.
    base, dot, suffix = name.partition(".")
    if (
        dot
        and base
        and suffix == base
        and base not in ("user", "self", "commentary")
        and base in functions
    ):
        return base
    return None


def _empty_invocation(schema):
    # Empty ATEM messages carry no evidence about parameters. Reject even
    # optional fields and unfamiliar constraints rather than guessing values.
    return (
        isinstance(schema, dict)
        and not schema.keys()
        - {
            "type",
            "properties",
            "required",
            "additionalProperties",
            "description",
            "title",
            "$schema",
        }
        and schema.get("type", "object") == "object"
        and schema.get("properties", {}) == {}
        and schema.get("required", []) == []
        and isinstance(schema.get("additionalProperties", False), bool)
    )


def unpack_call(name, body, functions):
    """Accept one complete ATEM call addressed to a declared function."""
    resolved = resolve_tool_name(name, functions)
    if resolved is None:
        raise InvalidToolCall("Invalid or undeclared tool call")
    schema = functions[resolved].get("parameters", {})
    if body.strip():
        match = CALL.fullmatch(body)
        if not match or html.unescape(match[1]) != name:
            raise InvalidToolCall("Invalid tool call")
        rest = match[2]
        if schema is None:
            schema = {}
    elif _empty_invocation(schema):
        rest = ""
    else:
        raise InvalidToolCall("Missing tool arguments")
    name = resolved
    raw = {}
    while rest:
        field = PARAM.match(rest)
        if not field or '<atem:parameter name="' in field[2]:
            raise InvalidToolCall("Invalid tool parameter")
        key = html.unescape(field[1])
        if key in raw:
            raise InvalidToolCall("Duplicate tool parameter")
        raw[key] = field[2]
        rest = rest[field.end() :]
    try:
        args = parse_arguments(raw, schema)
        arguments = json.dumps(args, ensure_ascii=False, allow_nan=False)
        arguments.encode("utf-8")  # Reject lone surrogate escapes before streaming.
    except (TypeError, ValueError, RecursionError) as exc:
        raise InvalidToolCall("Invalid tool arguments") from exc
    return {
        "id": "call_" + secrets.token_hex(10),
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def response_parts(text, functions, complete, *, native_stop=True):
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
            if not body.strip() and not native_stop:
                raise InvalidToolCall("Tool message interrupted")
            calls.append(unpack_call(name, body, functions))
    return visible, calls


_SPECIAL_TAIL = ("<|eom|>", "<|eot|>", "<|endoftext|>", "<|start|>")


def _trim_partial_tag(body):
    for tag in _SPECIAL_TAIL:
        for k in range(len(tag) - 1, 0, -1):
            if body.endswith(tag[:k]):
                return body[:-k]
    return body


def response_reasoning(text, complete=True):
    """Extract concatenated `to=self` reasoning text without partial control tags."""
    parts = []
    frames = text.split("<|eom|>")
    for i, frame in enumerate(frames):
        frame = frame.removeprefix("<|start|>assistant")
        frame = frame.split("<|eot|>", 1)[0].split("<|endoftext|>", 1)[0]
        match = FRAME.match(frame)
        if not match:
            continue
        name, body = match.groups()
        if name == "self":
            if not complete and i == len(frames) - 1:
                body = _trim_partial_tag(body)
            body = body.rstrip("\ufffd")
            if body:
                parts.append(body)
    return "\n\n".join(parts)


def build_timings(stats):
    """Build llama.cpp / Truth Benchmark compatible timings from engine stats."""
    if not isinstance(stats, dict):
        return {}
    out = {}
    prompt = stats.get("prompt")
    cached = stats.get("cached")
    if isinstance(prompt, int) and isinstance(cached, int):
        out["prompt_n"] = max(0, prompt - cached)
        out["cache_n"] = cached
    elif isinstance(cached, int):
        out["cache_n"] = cached
    prefill_s = stats.get("prefill_s")
    if isinstance(prefill_s, (int, float)):
        out["prompt_ms"] = round(float(prefill_s) * 1000.0, 2)
    pp = stats.get("pp")
    if isinstance(pp, (int, float)):
        out["prompt_per_second"] = float(pp)
    generated = stats.get("generated")
    if isinstance(generated, int):
        out["predicted_n"] = generated
    decode_s = stats.get("decode_s")
    if isinstance(decode_s, (int, float)):
        out["predicted_ms"] = round(float(decode_s) * 1000.0, 2)
    tg = stats.get("tg")
    if isinstance(tg, (int, float)):
        out["predicted_per_second"] = float(tg)
    proposed = stats.get("proposed")
    if isinstance(proposed, int):
        out["draft_n"] = proposed
    accepted = stats.get("accepted")
    if isinstance(accepted, int):
        out["draft_n_accepted"] = accepted
    for field in ("draft_pauses", "draft_paused_steps"):
        if isinstance(stats.get(field), int):
            out[field] = stats[field]
    steps = stats.get("steps")
    if isinstance(steps, int):
        out["verify_rounds"] = steps
    ttft = stats.get("ttft")
    if isinstance(ttft, (int, float)):
        out["ttft_ms"] = round(float(ttft) * 1000.0, 2)
    return out


_REPEATED_CLOSERS = re.compile(r"(?:</atem:(?:function_calls|invoke|parameter)>\s*){4}")


def _private_tag_loop(text):
    """Recognize a closed draft followed by spurious ATEM closing tags."""
    frames = text.split("<|eom|>")
    for frame in frames[:-1]:
        match = FRAME.match(frame.removeprefix("<|start|>assistant"))
        if not match or match[1] not in ("self", "commentary"):
            return False
    match = FRAME.match(frames[-1].removeprefix("<|start|>assistant"))
    if not match or match[1] != "self":
        return False
    body = match[2]
    start = body.rfind("<atem:function_calls>")
    end = body.find("</atem:function_calls>", start) if start >= 0 else -1
    return end > start >= 0 and bool(_REPEATED_CLOSERS.match(body, end))


class ToolLoop:
    """Stop a single unfinished tool argument or private loop with a long periodic suffix."""

    def __init__(self, tok, limit, functions, prefix=""):
        self.tok = tok
        self.limit = limit
        self.functions = functions
        self.prefix = prefix
        self.check_at = 512
        self.tag_check_at = 128
        self.recipient = None
        self._digits = {}

    def _check_draft_tags(self, out):
        # Decode only a short suffix unless it looks like repeated markup.
        if "</atem:" in self.tok.decode(out[-96:]) and _private_tag_loop(
            self.prefix + self.tok.decode(out)
        ):
            self.recipient = "self"
            return True
        return False

    def _is_digit(self, token_id):
        hit = self._digits.get(token_id)
        if hit is None:
            piece = self.tok.decode([token_id])
            hit = bool(piece) and piece.isascii() and piece.isdigit()
            self._digits[token_id] = hit
        return hit

    @staticmethod
    def _find_period(seq):
        return next(
            (
                n
                for n in range(1, 129)
                if seq[-1] == seq[-1 - n] and seq[n:] == seq[:-n]
            ),
            None,
        )

    def __call__(self, out):
        if not out or len(out) + 256 > self.limit or out[-1] in STOP:
            return False
        tag_probe = len(out) >= self.tag_check_at
        if tag_probe:
            self.tag_check_at = len(out) + 96
            tag_probe = len(set(out[-48:])) <= 20
        periodic = len(out) >= self.check_at
        if not periodic and not tag_probe:
            return False
        if not periodic:
            return self._check_draft_tags(out)
        self.check_at = len(out) + 128
        tail = out[-512:]
        period = self._find_period(tail)
        normalized = False
        if period is None and len(out) >= 1024:
            # Also catch incrementing-counter loops (e.g. tracker1, tracker2, ...)
            # where every token except ASCII digits repeats identically for 1024 tokens.
            norm_tail = [-1 if self._is_digit(t) else t for t in out[-1024:]]
            period = self._find_period(norm_tail)
            normalized = period is not None
        if period is None:
            return tag_probe and self._check_draft_tags(out)
        decoded = self.prefix + self.tok.decode(out)
        if _private_tag_loop(decoded):
            self.recipient = "self"
            return True
        frames = decoded.split("<|eom|>")
        for prior in frames[:-1]:
            prev = FRAME.match(prior.removeprefix("<|start|>assistant"))
            if not prev or prev[1] not in ("self", "commentary"):
                return False
        frame = FRAME.match(frames[-1].removeprefix("<|start|>assistant"))
        if not frame or frame[1] == "user":
            return False
        name, body = frame.groups()
        if name in ("self", "commentary"):
            if not normalized and (
                len(out) < 1024 or out[-1024 + period :] != out[-1024:-period]
            ):
                return False
            self.recipient = name
            return True
        resolved = resolve_tool_name(name, self.functions)
        if resolved is None:
            return False
        # Large file writes can legitimately contain repetitive data. Require
        # a longer run before interrupting arbitrary tool payloads.
        if (
            not normalized
            and resolved not in _RECOVERABLE_TOOLS
            and (len(out) < 1024 or out[-1024 + period :] != out[-1024:-period])
        ):
            return False
        invoke = (
            r'\s*<atem:function_calls>\s*<atem:invoke name="' + re.escape(name) + '">'
        )
        if (
            not re.match(invoke, body)
            or body.count("<atem:invoke") != 1
            or "</atem:invoke>" in body
            or body.count("<atem:parameter ") <= body.count("</atem:parameter>")
        ):
            return False
        self.recipient = resolved
        return True


def validate_recovery(recipient, calls):
    """Only a fresh, complete search or task list may leave recovery."""
    if len(calls) != 1 or calls[0]["function"]["name"] != recipient:
        raise InvalidToolCall("Unexpected recovery recipient")
    args = json.loads(calls[0]["function"]["arguments"])
    if recipient in _SEARCH_TOOLS:
        if not isinstance(args.get("pattern"), str) or not args["pattern"].strip():
            raise InvalidToolCall("Empty search pattern")
        return
    todos = args.get("todos")
    if (
        recipient != "todo_write"
        or set(args) != {"todos"}
        or not isinstance(todos, list)
        or not todos
        or any(
            not isinstance(item, dict)
            or set(item) != {"content", "status"}
            or not isinstance(item["content"], str)
            or not item["content"].strip()
            or item["status"] not in ("pending", "in_progress", "completed")
            for item in todos
        )
    ):
        raise InvalidToolCall("Invalid recovered task list")


def merge_retry_stats(stats, retry, total):
    """Charge discarded work to the one API request without counting its input twice."""
    for key in ("steps", "proposed", "accepted", "lookup_steps", "fused_steps"):
        stats[key] += retry[key]
    for key in ("draft_pauses", "draft_paused_steps"):
        if key in retry:
            stats[key] = stats.get(key, 0) + retry[key]
    for width, count in retry["verify_widths"].items():
        stats["verify_widths"][width] += count
    stats["generated"] = total
    stats["decode_s"] += retry["prefill_s"] + retry["decode_s"]
    stats["tg"] = round((total - 1) / max(stats["decode_s"], 1e-6), 2)


class StreamText:
    """Decode appended Muse byte-level tokens, retaining incomplete UTF-8 tails."""

    def __init__(self, tok):
        self.tok = tok
        self.offset = 0
        self.text = ""

    def parts(self, ids):
        piece = self.tok.decode(ids[self.offset :])
        if piece.endswith("\ufffd"):
            # Never commit a partial code point. Final decoding still uses all IDs.
            return None, None
        self.offset = len(ids)
        self.text += piece
        reasoning = (
            response_reasoning(self.text, complete=False)
            if "to=self<|message|>" in self.text
            else None
        )
        visible = (
            response_parts(self.text, {}, False)[0]
            if "to=user<|message|>" in self.text
            else None
        )
        return reasoning, visible

    def visible(self, ids):
        _, visible = self.parts(ids)
        return visible


def resolve_sampling(request, has_tools):
    """Build a Sampler when requested, or default to mild sampling on tool turns."""
    temp = request.get("temperature")
    top_p = request.get("top_p")
    top_k = request.get("top_k")
    rep = request.get("repetition_penalty")
    seed = request.get("seed")
    if temp is not None:
        if isinstance(temp, bool) or not isinstance(temp, (int, float)):
            raise ValueError("Invalid temperature")
        if not 0.0 <= temp <= 2.0:
            raise ValueError("Temperature out of range")
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise ValueError("Invalid top_p")
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p out of range")
    if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= VOCAB):
        raise ValueError("Invalid top_k")
    if rep is not None:
        if isinstance(rep, bool) or not isinstance(rep, (int, float)):
            raise ValueError("Invalid repetition_penalty")
        if not 1.0 <= rep <= 2.0:
            raise ValueError("repetition_penalty out of range")
    if seed is not None and type(seed) is not int:
        raise ValueError("Invalid seed")
    if temp is None:
        if not has_tools:
            return None
        temp = 0.6
        if rep is None:
            rep = 1.05
    elif float(temp) == 0.0:
        return None
    return Sampler(
        temperature=float(temp),
        top_p=0.95 if top_p is None else float(top_p),
        top_k=64 if top_k is None else top_k,
        repetition_penalty=1.0 if rep is None else float(rep),
        seed=seed,
    )


def resolve_stop_sequences(request):
    """Validate optional OpenAI `stop` sequences (string or up to 4 non-empty strings)."""
    raw = request.get("stop")
    if raw is None:
        return ()
    if isinstance(raw, str):
        return (raw,) if raw else ()
    if (
        isinstance(raw, list)
        and len(raw) <= 4
        and all(isinstance(item, str) for item in raw)
    ):
        return tuple(item for item in raw if item)
    raise ValueError("Invalid stop sequences")


def normalize(request, *, model_id=MODEL, int4=False):
    allowed = (model_id, "muse-glimmer-1.5-30b") if int4 else (model_id,)
    if not isinstance(request, dict) or request.get("model", model_id) not in allowed:
        raise ValueError("Invalid model")
    if request.get("draft_mode", "auto") not in ("auto", "on", "off"):
        raise ValueError("Invalid draft_mode")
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
            for p in body:
                if not isinstance(p, dict):
                    raise TypeError("Invalid message content part")
                ptype = p.get("type")
                if ptype in _IMAGE_PART_TYPES:
                    extract_image_url(p)
                elif ptype not in _TEXT_PART_TYPES:
                    raise ValueError("Unsupported content type")
        elif body is not None and not isinstance(body, str):
            raise ValueError("Invalid message content")
        for call in m.get("tool_calls") or ():
            fn = call["function"]
            if isinstance(fn["arguments"], str):
                fn["arguments"] = load_unique_json(fn["arguments"])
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
    if type(limit) is not int or not 1 <= limit <= MAX_LIMIT:
        raise InvalidOutputLimit("Invalid output budget")
    if request.get("n", 1) != 1:
        raise ValueError("Only one completion is supported")
    resolve_stop_sequences(request)
    resolve_sampling(request, bool(functions))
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


def resolve_backend(backend, device):
    if backend == "auto" and sys.platform == "win32":
        backend = "nvfp4"
    if backend == "nvfp4":
        return backend, device if device is not None else 0
    if backend not in ("auto", "int4"):
        raise ValueError("Expected auto, int4 or nvfp4 backend")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if backend == "auto" or device is None:
        try:
            import torch
        except ImportError:
            # Defer the INT4 dependency error to model load, even without --device.
            return ("nvfp4" if backend == "auto" else backend), device or 0
        count = torch.cuda.device_count()
        if device is None:
            device = 1 if sys.platform.startswith("linux") and count >= 2 else 0
            if (
                backend == "auto"
                and device
                and torch.cuda.get_device_capability(device) != (8, 6)
            ):
                device = 0
        if backend == "auto":
            if count and device >= count:
                raise ValueError(f"CUDA device {device} unavailable ({count} visible)")
            if count and torch.cuda.get_device_capability(device) == (12, 0):
                return "nvfp4", device
            backend = "int4" if count or INT4_DEFAULT.is_dir() else "nvfp4"
    return backend, device


def int4_assistant(value):
    selector = str(
        value if value is not None else os.getenv("QALT_ASSISTANT", "")
    ).strip()
    if selector.lower() == "none":
        return None
    path = resolve_int4_assistant(selector, INT4_ASSISTANT)
    if not selector and not path.is_dir():
        return None
    if selector.lower() == "ko" and not path.is_dir():
        raise ValueError(
            f"Assistant directory not found: {path}. "
            "Run: python -m glimmer.apply_ko_dflash2 --format int4"
        )
    return path


def active_model(rt):
    model = getattr(rt, "model_id", None)
    return model if isinstance(model, str) else MODEL


def gpu_rows(fields):
    try:
        output = subprocess.check_output(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.0,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return
    for line in output.splitlines():
        try:
            # Some Windows drivers report fractional temperatures.
            row = tuple(
                int(float(x)) if k == "temperature.gpu" else int(x)
                for x, k in zip(line.split(","), fields.split(","), strict=True)
            )
        except (ValueError, OverflowError):
            continue
        if len(row) == fields.count(",") + 1 and min(row) >= 0:
            yield row


def hardware_metrics():
    used = total = 0
    try:
        ram = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, _, value = line.partition(":")
            if name in ("MemTotal", "MemAvailable"):
                ram[name] = int(value.split()[0])
        used = max(0, ram["MemTotal"] - ram["MemAvailable"]) // 1024
        total = ram["MemTotal"] // 1024
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return {
        "cpu": 0.0,
        "ram_used": used,
        "ram_total": total,
        "gpus": [
            {"util": util, "temp": temp, "mem_used": used_mib, "mem_total": total_mib}
            for util, temp, used_mib, total_mib in gpu_rows(
                "utilization.gpu,temperature.gpu,memory.used,memory.total"
            )
        ],
    }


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
        host_prefix_mib=None,
        block_kv=None,
        selective_prefill=None,
        legacy_decode=False,
        warm_sleep=None,
        assistant=None,
        backend="nvfp4",
        device=None,
        model=None,
        model_id=None,
    ):
        self.backend, self.device = resolve_backend(backend, device)
        int4 = self.backend == "int4"
        self.model = Path(model) if model else (INT4_DEFAULT if int4 else DEFAULT)
        self.model_id = model_id or (INT4_MODEL if int4 else MODEL)
        self.assistant = (
            int4_assistant(assistant) if int4 else resolve_assistant(assistant)
        )
        self.legacy_decode = legacy_decode
        self.host_prefix = host_prefix
        self.host_prefix_mib = host_prefix_mib
        self._host_prefix = None
        if self.host_prefix:
            budget = (
                None
                if self.host_prefix_mib is None
                else max(0, int(self.host_prefix_mib)) << 20
            )
            if int4:
                from .sm86_warm import Sm86HostPrefix

                self._host_prefix = Sm86HostPrefix(budget)
            else:
                self._host_prefix = HostPrefix(budget)
        self.block_kv_cfg = BlockKvConfig.from_env(enabled=block_kv)
        if int4 and self.block_kv_cfg.enabled:
            print("Block KV is unavailable on INT4 and has been disabled.", flush=True)
            self.block_kv_cfg = BlockKvConfig.from_env(enabled=False)
        self.selective_prefill_cfg = SelectivePrefillConfig.from_env(
            enabled=selective_prefill
        )
        self.concise = concise and answer_budget
        self.answer_budget = answer_budget
        self.number_grammar = number_grammar
        self.ctx = ctx
        self.idle = idle
        self.warm_sleep_enabled = (
            default_warm_sleep_enabled() if warm_sleep is None else bool(warm_sleep)
        )
        self.warm_snapshot = None
        self.sleep_since = 0.0
        self.loaded_free_mib = None
        self.last_unload_reason = None
        self.smart_monitor = None
        self.engine = None
        self.on_unload = None
        self.last = 0
        self.requests = deque(maxlen=32)
        self.benchmarking = False
        self.active_since = None
        self.first_token = None
        self.tok_s = 0.0
        self.tok = TextTokenizer(self.model)

    def begin(self):
        self.first_token = None
        self.tok_s = 0.0
        self.active_since = time.monotonic()

    def progress(self, tokens):
        now = time.monotonic()
        if self.first_token is None:
            self.first_token = now
        elif now > self.first_token:
            self.tok_s = round((tokens - 1) / (now - self.first_token), 2)

    def record(self, prompt, stats, finish):
        self.requests.appendleft(
            {
                "time": time.time(),
                "duration_s": round(time.monotonic() - self.active_since, 4),
                "prompt_ms": round(stats.get("prefill_s", 0) * 1000, 2),
                "decode_tok_s": stats["tg"],
                "prefill_tok_s": stats.get("pp", 0),
                "reused": stats["cached"],
                "prompt_tokens": prompt,
                "finish": finish,
            }
        )

    def metrics(self, queued):
        rows = list(self.requests)
        engine = self.engine
        lanes = live_lanes(engine)
        state = "idle" if engine is not None else "unloaded"
        rate = 0.0
        if self.active_since is not None:
            if lanes:
                state = "generating" if any(r["output"] for r in lanes) else "reading"
                rate = round(sum(r["decode"] or 0.0 for r in lanes), 2)
            elif self.first_token is not None:
                state, rate = "generating", self.tok_s
            else:
                state = "reading"

        if self.benchmarking:
            state = "benchmark"

        def mean(field):
            return round(sum(row[field] for row in rows) / max(len(rows), 1), 2)

        kv = {}
        arena = getattr(engine, "paged_kv", None)
        if (
            arena is not None
            and self.backend == "nvfp4"
            and isinstance(arena.mapped_bytes, int)
        ):
            pair = getattr(engine, "pair_decoder", None)
            slots = pair.slots if pair else (engine,)
            kv["kv"] = {
                "paged": True,
                "active_slots": len(lanes),
                "peak_slots": pair.peak_slots if pair else 0,
                "mapped_bytes": [lane.paged_kv.mapped_bytes for lane in slots],
                "ring_bytes": [lane.rings.mapped_bytes for lane in slots[1:]],
                "primary_full_bytes": arena.bytes_for(self.ctx),
            }
        return {
            **kv,
            "engine": {
                "model": self.model_id,
                "version": VERSION,
                "backend": self.backend,
            },
            "live": {
                "state": state,
                "queued": queued,
                "tok_s": rate,
                "tok_s_mean": mean("decode_tok_s"),
                "prefill_tok_s_mean": mean("prefill_tok_s"),
            },
            "requests": rows,
            "hardware": hardware_metrics(),
        }

    def load(self):
        if self.engine is None:
            waking = self.warm_snapshot is not None
            print(
                "waking model from RAM" if waking else "loading the model",
                flush=True,
            )
            engine_type = Engine
            options = {"warm_snapshot": self.warm_snapshot}
            if self.backend == "int4":
                from .sm86_engine import Sm86Engine

                engine_type = Sm86Engine
                options["device"] = self.device
            self.engine = engine_type(
                self.model,
                self.ctx,
                None,
                True,
                self.assistant,
                number_grammar=self.number_grammar,
                answer_budget=self.answer_budget,
                **options,
            )
            if self.legacy_decode:
                self.engine.decode_options = DecodeOptions()
            if self.host_prefix:
                self.engine.host_prefix = self._host_prefix
                if self.backend != "int4":
                    self.engine.edit_cache = EditCheckpoints()
            if self.block_kv_cfg.enabled:
                self.engine.block_kv = BlockKvStore(self.block_kv_cfg)
            self.sleep_since = 0.0
            gpu = getattr(self.engine, "g", None)
            if gpu is not None and hasattr(gpu, "free_memory"):
                try:
                    free_bytes = gpu.free_memory()
                    self.loaded_free_mib = (
                        int(free_bytes) >> 20
                        if isinstance(free_bytes, (int, float))
                        else None
                    )
                except RuntimeError:
                    self.loaded_free_mib = None
            else:
                self.loaded_free_mib = None
            if self.smart_monitor is not None:
                self.smart_monitor.set_loaded_free_mib(self.loaded_free_mib)
            if self.warm_snapshot is not None:
                avail = available_ram_mib()
                if avail is not None and avail < 16384:
                    self.drop_warm_snapshot(reason="low_ram_after_wake")
            print("weights  loaded", flush=True)
        return self.engine

    def drop_warm_snapshot(self, reason="ram_pressure"):
        if self.warm_snapshot is not None:
            self.warm_snapshot.release()
            self.warm_snapshot = None
            print(f"warm snapshot dropped ({reason})", flush=True)

    def reset_kv(self):
        if self.engine is not None:
            self.engine.clear_prefix()
        # A sleeping engine has detached its RAM cache from the GPU object.
        if self._host_prefix is not None:
            self._host_prefix.saved = None

    def _release_engine(self, reason, *, preserve_prefix):
        engine = self.engine
        if engine is not None:
            if preserve_prefix:
                if self._host_prefix is not None:
                    self._host_prefix.archive_for_sleep(engine)
                    engine.host_prefix = None
                engine.clear_prefix()
            else:
                self.reset_kv()
            engine.g.close()
            self.engine = None
        else:
            self.reset_kv()
        self.loaded_free_mib = None
        self.last_unload_reason = reason
        self.requests.clear()
        self.first_token = self.active_since = None
        self.tok_s = 0.0
        if self.smart_monitor is not None:
            self.smart_monitor.set_loaded_free_mib(None)
        if self.on_unload:
            self.on_unload()
        label = (
            "model warm-slept" if self.warm_snapshot is not None else "model unloaded"
        )
        print(f"{label} ({reason})", flush=True)

    def sleep(self, reason="idle"):
        if self.engine is None:
            return
        if self.warm_sleep_enabled and self.warm_snapshot is None:
            snapshot_type = WarmSnapshot
            if self.backend == "int4":
                from .sm86_warm import Sm86WarmSnapshot

                snapshot_type = Sm86WarmSnapshot
            self.warm_snapshot = snapshot_type.capture(self.engine)
        self.sleep_since = time.monotonic()
        self._release_engine(reason, preserve_prefix=True)

    def unload(self, cold=True, reason="unload"):
        sleeping = self.warm_snapshot is not None or (
            self._host_prefix is not None and self._host_prefix.saved is not None
        )
        if self.engine is None and not (cold and sleeping):
            return
        if cold:
            self.drop_warm_snapshot(reason=reason)
            self.sleep_since = 0.0
        self._release_engine(reason, preserve_prefix=not cold)


class LocalServer(ThreadingHTTPServer):
    dashboard = None
    no_auth = False
    pair_decode = False
    max_batch_size = 4

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pending = queue.Queue(maxsize=32)
        self.queue_lock = threading.Lock()
        self.closing = False

    def shutdown(self):
        # Stop accepting work immediately. Only the GPU owner drains the queue.
        with self.queue_lock:
            self.closing = True
        super().shutdown()

    def dispatch(self, job):
        jobs = [job]
        if self.pair_decode and self.runtime.backend == "nvfp4":
            from .pair_api import eligible, try_pair

            if eligible(job[1]):
                try:
                    second = self.pending.get(timeout=0.008)
                    if self.closing:
                        second[2].cancel()
                    else:
                        jobs.append(second)
                except queue.Empty:
                    pass
                try:
                    if try_pair(self, jobs, sys.modules[__name__]):
                        return
                except Exception as exc:  # noqa: BLE001 - release both HTTP workers
                    for _, _, done in jobs:
                        if not done.done():
                            done.set_exception(exc)
                    return
        for handler, req, done in jobs:
            try:
                handler.chat(req)
            except Exception as exc:  # noqa: BLE001 - propagate to HTTP worker
                done.set_exception(exc)
            else:
                done.set_result(None)

    def serve_forever(self, poll_interval=0.5):
        # HTTP readers can answer telemetry during inference. Only this caller
        # may touch the CUDA context, including dashboard and idle operations.
        self.listener = threading.Thread(
            target=super().serve_forever, args=(poll_interval,), daemon=True
        )
        self.listener.start()
        try:
            while self.listener.is_alive() and not self.closing:
                try:
                    handler, req, done = self.pending.get(timeout=poll_interval)
                except queue.Empty:
                    pass
                else:
                    if self.closing:
                        done.cancel()
                        break
                    self.dispatch((handler, req, done))
                    del handler, req, done
                if not self.closing:
                    self.service_actions()
        finally:
            with self.queue_lock:
                self.closing = True
                while not self.pending.empty():
                    self.pending.get_nowait()[2].cancel()
            if self.listener.is_alive():
                self.shutdown()
            self.listener.join()

    def submit_chat(self, handler, req):
        done = Future()
        with self.queue_lock:
            if self.closing or getattr(self.runtime, "benchmarking", False) is True:
                raise CancelledError
            self.pending.put_nowait((handler, req, done))
        done.result()

    def get_request(self):
        client, addr = super().get_request()
        client.settimeout(20)
        return client, addr

    def service_actions(self):
        if threading.current_thread() is getattr(self, "listener", None):
            return
        rt = self.runtime
        if self.dashboard:
            self.dashboard.poll()
            self.dashboard.telemetry.performance.flush()
            if getattr(rt, "benchmarking", False) is True:
                self.dashboard.center.run()
                return
        now = time.monotonic()
        if rt.idle and rt.engine is not None and now - rt.last >= rt.idle:
            if isinstance(rt, Runtime):
                rt.sleep(reason="idle_timeout")
            else:
                rt.unload()
            if self.dashboard:
                self.dashboard.sync()
        monitor = getattr(rt, "smart_monitor", None)
        if isinstance(monitor, SmartUnloadMonitor):
            loaded = rt.engine is not None
            idle_s = max(0.0, now - rt.last) if loaded else 0.0
            has_warm = getattr(rt, "warm_snapshot", None) is not None
            sleep_s = (
                max(0.0, now - getattr(rt, "sleep_since", now))
                if not loaded and has_warm
                else 0.0
            )
            action, reason = monitor.evaluate(
                loaded=loaded,
                idle_seconds=idle_s,
                has_warm_snapshot=has_warm,
                warm_sleep_seconds=sleep_s,
                loaded_free_mib=getattr(rt, "loaded_free_mib", None),
            )
            if action == "sleep":
                rt.sleep(reason=reason)
                if self.dashboard:
                    self.dashboard.sync()
            elif action == "cold_unload":
                rt.unload(cold=True, reason=reason)
                if self.dashboard:
                    self.dashboard.sync()
            elif action == "drop_warm":
                rt.drop_warm_snapshot(reason=reason)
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
        if getattr(self.server, "no_auth", False):
            valid = ipaddress.ip_address(self.client_address[0]).is_loopback
        else:
            valid = secrets.compare_digest(
                self.headers.get("Authorization", "").encode(), self.server.auth
            )
        if self.headers.get("Origin") or not valid:
            self.reply(401, {"error": {"message": "Local authorization required"}})
            return False
        return True

    def do_GET(self):
        rt = getattr(self.server, "runtime", None)
        ctx = getattr(rt, "ctx", 262144)
        if self.path == "/health":
            return self.reply(
                200,
                {
                    "status": "ok",
                    "service": "qalt-native",
                    "loaded": getattr(rt, "engine", None) is not None,
                    "model": active_model(rt),
                    "backend": getattr(rt, "backend", "nvfp4"),
                    "device": getattr(rt, "device", 0),
                    "max_context": ctx,
                    "version": VERSION,
                },
            )
        if self.path == "/metrics":
            if (
                not ipaddress.ip_address(self.client_address[0]).is_loopback
                and not self.authorized()
            ):
                return
            return self.reply(200, rt.metrics(self.server.pending.qsize()))
        if not self.authorized():
            return
        if self.path != "/v1/models":
            return self.reply(404, {"error": {"message": "Unknown route"}})
        self.reply(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": active_model(rt),
                        "object": "model",
                        "owned_by": "qalt",
                        "context_length": ctx,
                        "max_model_len": ctx,
                        "n_ctx": ctx,
                        "total_slots": 1,
                        "kv_cache_dtype": "fp16"
                        if getattr(rt, "backend", None) == "int4"
                        else "int8",
                        "engine_version": VERSION,
                    }
                ],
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
        if self.path not in ("/v1/chat/completions", "/v1/vram"):
            return self.reply(404, {"error": {"message": "Unknown route"}})
        try:
            req = self.read_json()
        except (ValueError, RecursionError):
            return self.reply(400, {"error": {"message": "Invalid JSON"}})
        if self.path == "/v1/vram":
            return self.peer_vram(req)
        labels = (
            self.headers.get_all("X-QALT-Session", [])
            if hasattr(self.headers, "get_all")
            else []
        )
        if len(labels) > 1 or (
            labels and (len(labels[0]) > 256 or not labels[0].isprintable())
        ):
            return self.reply(
                400, api_error("invalid_request", "Invalid session label")
            )
        self.session_label = labels[0] if labels else ""
        # A reporting label only. Never route requests or select KV by this value.
        from .performance import client_name

        label = client_name(self.headers.get("X-QALT-Client", "api"))
        self.source = "openai" if label in ("web", "api") else label
        if isinstance(req, dict) and self.headers.get(
            "X-QALT-Include-Reasoning", ""
        ).strip().lower() in ("1", "true"):
            req.setdefault("include_reasoning", True)
        try:
            self.server.submit_chat(self, req)
        except (queue.Full, CancelledError):
            return self.reply(503, api_error("busy", "Chat queue unavailable"))

    def peer_vram(self, req):
        rt = self.server.runtime
        if rt.backend != "int4":
            return self.reply(404, {"error": {"message": "Unknown route"}})
        if not isinstance(req, dict) or req.get("peer") is not True:
            return self.reply(400, api_error("invalid_request", "Expected peer=true"))
        reserve = req.get("reserve_mib")
        if reserve is not None and (type(reserve) is not int or reserve < 0):
            return self.reply(400, api_error("invalid_request", "Invalid reserve_mib"))
        # Single-device INT4 never needs to release allocations on the peer.
        free = dict(gpu_rows("index,memory.free"))
        peer = 1 if rt.device == 0 else 0
        if peer not in free:
            return self.reply(503, api_error("peer_unavailable", "No peer GPU reading"))
        self.reply(200, {"ok": True, "lent": 0, "vram_free_mib": free[peer]})

    def read_json(self):
        size = int(self.headers.get("Content-Length", "0"))
        if (
            not 0 < size <= MAX_BODY
            or self.headers.get_content_type() != "application/json"
            or "Transfer-Encoding" in self.headers
            or len(self.headers.get_all("Content-Length")) != 1
        ):
            raise ValueError("Expected JSON")
        return load_unique_json(self.rfile.read(size))

    def chat(self, req):
        rt = self.server.runtime
        if isinstance(rt, Runtime):
            rt.begin()
        try:
            self._chat(rt, req)
        finally:
            if isinstance(rt, Runtime):
                # The request owner, not record(), ends the busy interval.
                rt.active_since = None

    def _chat(self, rt, req):
        self.streaming = False
        self.monitor = self.server.dashboard
        try:
            int4 = getattr(rt, "backend", None) == "int4"
            messages, tools, functions, limit, effort = normalize(
                req, model_id=active_model(rt), int4=int4
            )
            image_urls = extract_image_urls(messages)
            if int4 and not functions and req.get("temperature") is None:
                req = {**req, "temperature": 0.5}
            images = preprocess_images(image_urls) if image_urls else None
            ids, short = prepare_request(
                rt.tok,
                messages,
                effort,
                limit,
                tools=tools or None,
                concise=rt.concise,
                ctx=rt.ctx,
                image_token_counts=[img.num_tokens for img in images]
                if images
                else None,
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
                    f"QALT output budget must be an integer from 1 to {MAX_LIMIT}.",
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
            self.complete(
                rt, ids, functions, limit, req, short, messages=messages, images=images
            )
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

    def complete(self, rt, ids, functions, limit, req, short, messages=(), images=None):
        flow = Handler.completion_flow(
            self, rt, ids, functions, limit, req, short, messages, images
        )
        try:
            engine, options = next(flow)
            if isinstance(engine, Engine):
                engine.select_session(getattr(self, "session_label", ""))
            prepare_chat(engine, ids)
            flow.send(engine.generate(ids, limit, **options))
        except StopIteration:
            pass
        finally:
            flow.close()

    def completion_flow(
        self, rt, ids, functions, limit, req, short, messages=(), images=None
    ):
        base = {
            "id": "chatcmpl-" + secrets.token_hex(12),
            "created": int(time.time()),
            "model": active_model(rt),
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
        effort, effort_src = resolve_effort(req)
        if self.monitor:
            self.monitor.begin(self.source, len(ids), effort, effort_src)
        emit_reasoning = req.get("include_reasoning", not functions) is True
        sent = ""
        sent_reasoning = ""
        stop_seqs = resolve_stop_sequences(req)
        stop_filter = StopSequenceFilter(stop_seqs) if stop_seqs else None
        raw_visible_len = 0
        decoder = StreamText(rt.tok)
        checked = 0.0
        last = time.monotonic()

        def update(out, offset=0):
            nonlocal sent, sent_reasoning, checked, last, raw_visible_len
            if isinstance(rt, Runtime):
                rt.progress(offset + len(out))
            if self.monitor:
                self.monitor.progress(offset + len(out))
            if not self.streaming:
                return
            now = time.monotonic()
            if checked > 0.0 and now - checked < 0.05:
                return
            # A recovery attempt is buffered until its recipient is verified.
            if offset:
                reasoning, text = None, None
            else:
                reasoning, text = decoder.parts(out)
            emitted = False
            if (
                emit_reasoning
                and reasoning
                and reasoning.startswith(sent_reasoning)
                and len(reasoning) > len(sent_reasoning)
            ):
                chunk({"reasoning_content": reasoning[len(sent_reasoning) :]})
                sent_reasoning = reasoning
                emitted = True
            if text and len(text) > raw_visible_len:
                if stop_filter is not None:
                    piece = stop_filter.push(text[raw_visible_len:])
                    raw_visible_len = len(text)
                    if piece:
                        chunk({"content": piece})
                        sent += piece
                        emitted = True
                elif text.startswith(sent) and len(text) > len(sent):
                    chunk({"content": text[len(sent) :]})
                    sent = text
                    raw_visible_len = len(text)
                    emitted = True
            if emitted:
                checked = last = now
            elif now - last > 4:
                self.wfile.write(b": working\n\n")
                checked = last = now
            elif checked > 0.0:
                checked = now

        print("s1 read", flush=True)
        sampling = resolve_sampling(req, bool(functions))
        guard = (
            ToolLoop(rt.tok, limit, functions) if functions and limit >= 1024 else None
        )
        stop_matched = False

        def stop_check(out):
            nonlocal stop_matched
            if guard is not None and guard(out):
                return True
            if stop_seqs:
                if stop_filter is not None and stop_filter.stopped:
                    stop_matched = True
                    return True
                vis, _ = response_parts(rt.tok.decode(out), {}, False)
                if vis and any(seq in vis for seq in stop_seqs):
                    stop_matched = True
                    return True
            return False

        stop_hook = stop_check if (guard is not None or stop_seqs) else None
        gen_opts = {"sampling": sampling} if sampling is not None else {}
        if "draft_mode" in req:
            gen_opts["draft_mode"] = req["draft_mode"]
        if images:
            gen_opts["images"] = images
        sel_cfg = getattr(rt, "selective_prefill_cfg", None)
        if req.get("selective_prefill") is True:
            sel_cfg = SelectivePrefillConfig.from_env(enabled=True)
        if sel_cfg is not None and sel_cfg.enabled:
            gen_opts["selective_prefill"] = sel_cfg
        out, stats = yield (
            engine,
            dict(
                on_tokens=update,
                on_prefix=self.monitor.prefix if self.monitor else None,
                stop_when=stop_hook,
                reuse=True,
                tools=bool(functions),
                concise=short,
                **gen_opts,
            ),
        )
        total = len(out)
        prefix = ""
        recipient = guard.recipient if guard else None
        if recipient and not sent:
            # Never repair or dispatch the partial command. Only allow a fresh
            # attempt at a known, validated tool. Other cases get text only.
            targets = ("self", "user") if recipient in _RECOVERABLE_TOOLS else ("user",)
            for target in targets:
                prefix = f" to={target}<|message|>"
                seed = rt.tok.encode(prefix)
                offset = total + len(seed)
                retry_guard = (
                    ToolLoop(rt.tok, limit - offset, functions, prefix)
                    if target == "self"
                    else None
                )
                if isinstance(engine, Engine):
                    engine.select_session(getattr(self, "session_label", ""))
                out, retry = engine.generate(
                    [*ids, *seed],
                    limit - offset,
                    on_tokens=lambda tokens, base=offset: update(tokens, base),
                    stop_when=retry_guard,
                    reuse=True,
                    tools=True,
                    **gen_opts,
                )
                total = offset + len(out)
                merge_retry_stats(stats, retry, total)
                if not retry_guard or not retry_guard.recipient:
                    break
            print(f"tool loop discarded={offset - len(seed)}", flush=True)
        done = out[-1] in STOP or stop_matched
        decoded = prefix + rt.tok.decode(out)
        text, calls = response_parts(
            decoded, functions, done, native_stop=out[-1] in STOP
        )
        reasoning = response_reasoning(decoded, complete=True) if emit_reasoning else ""
        if calls and is_cross_turn_tool_loop(messages, calls):
            print(f"cross-turn tool loop blocked discarded={total}", flush=True)
            calls = []
            if not sent and not text:
                forced_prefix = " to=user<|message|>"
                seed = rt.tok.encode(forced_prefix)
                offset = total + len(seed)
                rem = limit - offset
                if rem >= 64:
                    if isinstance(engine, Engine):
                        engine.select_session(getattr(self, "session_label", ""))
                    out, retry = engine.generate(
                        [*ids, *seed],
                        min(rem, 2048),
                        on_tokens=lambda tokens, base=offset: update(tokens, base),
                        reuse=True,
                        tools=False,
                        **gen_opts,
                    )
                    total = offset + len(out)
                    merge_retry_stats(stats, retry, total)
                    done = out[-1] in STOP
                    text, _ = response_parts(
                        forced_prefix + rt.tok.decode(out), {}, done
                    )
            calls = []
            if not text:
                text = ui(
                    "동일한 도구 호출이 반복되어 루프를 자동 중단했습니다. 직전 도구 결과를 바탕으로 이어서 질문하거나 `/compact`로 대화를 정리해 주세요.",
                    "Stopped a repeated tool-call loop automatically. Continue from the previous tool results or run /compact.",
                )
                done = True
        if stop_seqs and text:
            final_filter = StopSequenceFilter(stop_seqs)
            filtered = final_filter.push(text) + final_filter.finish()
            if final_filter.stopped:
                stop_matched = True
                done = True
                text = filtered
                # Do not leave stop-tail tokens in the reusable GPU prefix.
                if hasattr(engine, "_clear_active"):
                    engine._clear_active()
        if prefix and calls:
            validate_recovery(recipient, calls)
        if done and not text and not calls and not stop_matched:
            raise MissingAnswer("Missing user response")
        if not done and not text:
            text = ui(
                "생성 한도에 도달했습니다. 출력 토큰 한도를 늘리거나 요청을 나눠 주세요.",
                "Output limit reached. Increase the token budget or split the request.",
            )
        reason = "tool_calls" if calls else ("stop" if done else "length")
        if isinstance(rt, Runtime) and self.source != "soak":
            rt.record(len(ids), stats, reason)
        if self.monitor:
            metrics = self.monitor.finish(stats, reason, len(calls))
        usage = {
            "prompt_tokens": len(ids),
            "completion_tokens": total,
            "total_tokens": len(ids) + total,
            "prompt_tokens_details": {"cached_tokens": stats["cached"]},
        }
        print(
            f"s1 done pp={len(ids)}/{stats['cached']}c tg={total} {stats['tg']}t/s finish={reason} calls={len(calls)}",
            flush=True,
        )
        effective = {"reasoning_effort": effort}
        if "draft_mode" in stats:
            effective["draft_mode"] = stats["draft_mode"]
        if "batch_index" in stats:
            effective.update(
                batch_index=stats["batch_index"],
                batch_size=stats.get("batch_size", 2),
                prefill_yields=stats["chunk_yields"],
            )
        timings = build_timings(stats)
        if self.streaming:
            if (
                emit_reasoning
                and reasoning
                and reasoning.startswith(sent_reasoning)
                and len(reasoning) > len(sent_reasoning)
            ):
                chunk({"reasoning_content": reasoning[len(sent_reasoning) :]})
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
                        "effective_settings": effective,
                        **({"timings": timings} if timings else {}),
                        **({"metrics": metrics} if self.source == "web" else {}),
                    }
                )
            self.event(None)
        else:
            message = {"role": "assistant", "content": text or None}
            if emit_reasoning and reasoning:
                message["reasoning_content"] = reasoning
            if calls:
                message["tool_calls"] = calls
            self.reply(
                200,
                {
                    **base,
                    "object": "chat.completion",
                    "usage": usage,
                    "effective_settings": effective,
                    **({"timings": timings} if timings else {}),
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": reason}
                    ],
                },
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "nvfp4", "int4"), default="auto")
    parser.add_argument("--device", type=int, help="CUDA device ordinal")
    parser.add_argument(
        "--model", type=Path, help="Local weights and tokenizer directory"
    )
    parser.add_argument("--ctx", type=int, default=262144)
    parser.add_argument("--model-id", help="Name advertised by the local API")
    parser.add_argument("--port", type=int, default=18090)
    parser.add_argument(
        "--pair-decode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Continuously batch NVFP4 chats with interleaved prefill",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        choices=range(1, 5),
        default=4,
        help="Limit active NVFP4 requests (1 disables batching, default 4)",
    )
    parser.add_argument(
        "--no-paged-kv",
        action="store_true",
        help="Use contiguous KV storage (at most two active requests)",
    )
    parser.add_argument(
        "--preload", action="store_true", help="Load weights before serving"
    )
    parser.add_argument(
        "--no-auth",
        action="store_true",
        help="Trust loopback callers without a bearer token",
    )
    parser.add_argument(
        "--idle",
        type=int,
        default=300,
        help="Idle seconds before unload/warm-sleep (0 = keep loaded on AC)",
    )
    parser.add_argument(
        "--warm-sleep",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Back up pre-repacked weights in host RAM on sleep for fast wake",
    )
    parser.add_argument(
        "--smart-unload",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Auto-sleep/unload when other GPU workloads, fullscreen games, or battery are detected",
    )
    parser.add_argument(
        "--cold-idle",
        type=int,
        default=7200,
        help="Seconds asleep before dropping the host RAM warm snapshot (0 = keep until RAM pressure)",
    )
    parser.add_argument(
        "--battery-idle",
        type=int,
        default=30,
        help="Seconds idle on battery before sleeping so the dGPU can power down",
    )
    parser.add_argument(
        "--preempt-apps",
        default="",
        help="Comma-separated exe basenames that always trigger smart sleep",
    )
    parser.add_argument(
        "--no-host-prefix",
        action="store_true",
        help="Disable the interrupted-context RAM backup and local edit checkpoints",
    )
    parser.add_argument(
        "--host-prefix-mib",
        type=int,
        help="Host RAM LRU prefix cache budget in MiB (default: 4096)",
    )
    parser.add_argument(
        "--block-kv",
        action="store_true",
        help="Enable opt-in Global NoPE 13-layer block KV assembly cache",
    )
    parser.add_argument(
        "--selective-prefill",
        action="store_true",
        help="Enable opt-in BM25+IDF^2+Bigram question-first selective prefill",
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
    parser.add_argument(
        "--assistant",
        type=str,
        default=None,
        help="DFlash-2 directory, 'ko', 'stock', or 'none' (INT4 only)",
    )
    args = parser.parse_args()
    if args.no_paged_kv:
        os.environ["QALT_PAGED_KV"] = "0"
    if (args.dashboard_tailnet or args.dashboard_history) and not args.dashboard_port:
        parser.error("Dashboard options require --dashboard-port")
    if not 1 <= args.ctx <= 262144 or (args.device is not None and args.device < 0):
        parser.error("Expected --ctx in 1..262144 and a non-negative --device")
    try:
        backend, device = resolve_backend(args.backend, args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if backend == "int4":
        try:
            assistant_path = int4_assistant(args.assistant)
        except ValueError as exc:
            parser.error(str(exc))
        check_assistant = assistant_path is not None
        if args.model is None and not INT4_DEFAULT.is_dir():
            parser.error("Specify --model for INT4 weights")
    else:
        if device != 0:
            parser.error(
                "NVFP4 uses CUDA device 0. Select it with CUDA_VISIBLE_DEVICES."
            )
        assistant_path = resolve_assistant(args.assistant)
        check_assistant = (
            args.assistant is not None or os.environ.get("QALT_ASSISTANT", "").strip()
        )
    if check_assistant and not assistant_path.is_dir():
        hint = ""
        if assistant_path == Path(KO_ASSISTANT):
            hint = " Run: python -m glimmer.apply_ko_dflash2"
        parser.error(f"Assistant directory not found: {assistant_path}.{hint}")
    key = os.environ.pop("QALT_API_KEY", "")
    if (not args.no_auth and (len(key) < 24 or not key.isascii())) or args.idle < 0:
        parser.error(
            "Set QALT_API_KEY to a random ASCII token of at least 24 characters and --idle to a non-negative value"
        )
    if args.cold_idle < 0 or args.battery_idle < 0:
        parser.error("--cold-idle and --battery-idle must be non-negative")
    with LocalServer(("127.0.0.1", args.port), Handler) as server:
        server.no_auth = args.no_auth
        server.max_batch_size = args.max_batch_size
        server.pair_decode = args.pair_decode and args.max_batch_size > 1
        server.auth = None if args.no_auth else ("Bearer " + key).encode()
        server.runtime = Runtime(
            args.ctx,
            args.idle,
            backend=backend,
            device=device,
            model=args.model,
            model_id=args.model_id,
            number_grammar=not args.no_number_grammar,
            answer_budget=not args.no_answer_budget,
            concise=not args.no_concise,
            host_prefix=not args.no_host_prefix,
            host_prefix_mib=args.host_prefix_mib,
            block_kv=True if args.block_kv else None,
            selective_prefill=True if args.selective_prefill else None,
            legacy_decode=args.legacy_decode,
            warm_sleep=args.warm_sleep,
            assistant=args.assistant if backend == "int4" else assistant_path,
        )
        smart_enabled = (
            default_smart_unload_enabled()
            if args.smart_unload is None
            else bool(args.smart_unload)
        )
        preempt_apps = parse_preempt_apps(
            os.environ.get("QALT_PREEMPT_APPS", "")
        ) | parse_preempt_apps(args.preempt_apps)
        monitor = SmartUnloadMonitor(
            SmartUnloadConfig(
                enabled=smart_enabled,
                device_index=device,
                battery_idle_s=float(args.battery_idle),
                cold_idle_s=float(args.cold_idle),
                preempt_apps=preempt_apps,
            )
        )
        server.runtime.smart_monitor = monitor
        if args.preload:
            server.runtime.load()
            server.runtime.last = time.monotonic()
        if args.dashboard_port:
            from .dashboard import Dashboard

            server.dashboard = Dashboard(
                server.runtime,
                server.runtime.model_id,
                server.runtime.model,
                Handler,
                args.dashboard_port,
                args.dashboard_tailnet,
                args.dashboard_history,
            )
            server.dashboard.center.owner = server
            server.dashboard.start()
        monitor.start()
        if args.exit_on_stdin_close:

            def watch():
                sys.stdin.buffer.read()
                server.shutdown()

            threading.Thread(target=watch, daemon=True).start()
        print(
            f"QALT local server ready (idle={args.idle}s "
            f"warm_sleep={'on' if server.runtime.warm_sleep_enabled else 'off'} "
            f"smart_unload={'on' if smart_enabled else 'off'} "
            f"assistant={assistant_path.name if assistant_path else 'none'})",
            flush=True,
        )
        try:
            server.serve_forever(poll_interval=0.05 if server.dashboard else 0.5)
        except KeyboardInterrupt:
            pass
        finally:
            monitor.stop()
            if server.dashboard:
                server.dashboard.close()
            server.runtime.unload(cold=True, reason="shutdown")


if __name__ == "__main__":
    main()
