"""Loopback, one request at a time, streaming QALT server."""

import argparse
import ctypes as ct
import json
import math
import os
import secrets
import time
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

if __package__:
    from . import chat
    from .engine import Engine, SamplingUnavailable
else:
    import chat
    from engine import Engine, SamplingUnavailable

from glimmer.guards import NonFiniteLogits

alias = "mistral-5-nano-uncensored"


def sampling_settings(data):
    def number(name, default):
        value = data.get(name, default)
        if type(value) not in (int, float) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative float")
        try:
            native = ct.c_float(value).value
        except OverflowError as exc:
            raise ValueError(f"{name} is out of range") from exc
        if not math.isfinite(native) or (value and native == 0):
            raise ValueError(f"{name} is out of range")
        return float(value)

    temperature = number("temperature", 0.0)
    top_p = number("top_p", 1.0)
    penalty = number("repetition_penalty", 1.0)
    top_k = data.get("top_k", 0)
    seed = data.get("seed")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if penalty < 1:
        raise ValueError("repetition_penalty must be at least 1")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer or null")
    if seed is None:
        seed = secrets.randbits(64) if temperature > 0 else 0
    return dict(temperature=temperature, top_p=top_p, top_k=top_k,
                repetition_penalty=penalty, seed=seed)


class Handler(BaseHTTPRequestHandler):
    streaming = False

    def setup(self):
        super().setup()
        self.connection.settimeout(120)

    def event(self, record):
        self.wfile.write(("data: " + chat.dump(record) + "\n\n").encode())

    def fail(self, reason, status, code=None):
        data = {"error": {"message": str(reason), "code": code or status}}
        if self.streaming:
            self.event(data)
            self.wfile.write(b"data: [DONE]\n\n")
        else:
            self.send_json(data, status)

    def loan(self, data):
        # Opt-in, loopback only. Never interpret a public chat API key as admin access.
        key = getattr(self.server, "vram_key", "")
        if (
            not key
            or self.client_address[0] != "127.0.0.1"
            or not secrets.compare_digest(
                self.headers.get("Authorization", "").encode(),
                ("Bearer " + key).encode(),
            )
        ):
            return self.fail("VRAM control unavailable", 403)
        target = data["reserve_mib"]
        if target is None:
            target = 0
        if type(target) is not int or not 0 <= target <= 18000:
            raise ValueError("reserve_mib must be 0..18000")
        if target:
            with open("/proc/meminfo") as f:
                free = next(
                    int(line.split()[1])
                    for line in f
                    if line.startswith("MemAvailable:")
                )
            if free < (target + 8192) * 1024:
                return self.fail("insufficient system RAM", 409)
        try:
            free, lent = self.model.lend(target)
        except RuntimeError:
            if target:
                self.model.lend(0)
            return self.fail("could not change VRAM allocation", 409)
        self.server.lent = lent >> 20
        self.send_json(
            {
                "status": "ok",
                "peer": True,
                "vram_free_mib": free,
                "lent": self.server.lent,
            }
        )

    @property
    def model(self):
        return self.server.model

    def log_message(self, *args):
        pass

    def send_json(self, data, status=200):
        b = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        model = self.model
        if self.path == "/health":
            return self.send_json(
                {
                    "status": "ok",
                    "backend": "qalt-native",
                    "tensor_prefill": model.fast,
                    "model": alias,
                    "mtp": model.mtp,
                    "dflash2": model.flash,
                    "draft_width": model.width if model.flash else None,
                    "max_context": model.context_length,
                    "streaming": True,
                    "tools": True,
                    "lent": getattr(self.server, "lent", 0),
                    "version": "1.9.0",
                    "guards": True,
                    "stop_sequences": True,
                }
            )
        if self.path == "/v1/models":
            return self.send_json(
                {
                    "object": "list",
                    "data": [
                        {"id": alias, "object": "model", "context_length": model.context_length}
                    ],
                }
            )
        if self.path == "/props":
            return self.send_json({"default_generation_settings": {"n_ctx": model.context_length}})
        self.send_error(404)

    def do_POST(self):
        model = self.model
        if self.path not in ("/v1/chat/completions", "/v1/vram"):
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get("Transfer-Encoding") or not 0 < length <= 2097152:
                raise ValueError("invalid body length")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise TypeError("expected a JSON object")
            if self.path == "/v1/vram":
                return self.loan(data)
            stream = data.get("stream", False)
            opts = data.get("stream_options") or {}
            if (
                not isinstance(stream, bool)
                or not isinstance(opts, dict)
                or data.get("n", 1) != 1
            ):
                raise ValueError("expected one completion and boolean stream")
            if data.get("model", alias) != alias:
                raise ValueError("unknown model")
            sampling = sampling_settings(data)
            stops = chat.resolve_stop_sequences(data)
            ids, allowed, kind = chat.encode(model.tok, data, model.context_length)
            limit = data.get("max_completion_tokens", data.get("max_tokens", 4096))
            if type(limit) is not int or limit < 1:
                raise ValueError("expected a positive token limit")
            limit = min(limit, model.context_length - len(ids))
            requested_budget = int(data.get("reasoning_budget_tokens", 1024))
            effort = chat.reasoning_effort(data)
            if effort == "off":
                requested_budget = 0
            budget = max(0, min(requested_budget, limit - chat.answer_reserve(limit)))
            mtp = data.get("mtp", model.mtp)
            if not isinstance(mtp, bool):
                raise TypeError("mtp must be boolean")
            flash = data.get("dflash2", model.flash)
            if not isinstance(flash, bool):
                raise TypeError("dflash2 must be boolean")
            if (flash and not model.flash) or (mtp and not model.mtp):
                raise ValueError("requested draft model is not loaded")
            width = data.get("draft_width", model.width)
            if "draft_width" in data and (
                not flash or type(width) is not int or width not in (1, 3, 7)
            ):
                raise ValueError("draft_width requires DFlash-2 and must be 1, 3 or 7")
            # The server is single-threaded. Scope this override to one request.
            cache = data.get("prefix_cache", not model.flash)
            if not isinstance(cache, bool) or (cache and model.flash):
                raise ValueError("prefix_cache requires MTP or plain mode")
            base = {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "created": int(time.time()),
                "model": alias,
                "effective_settings": {
                    "reasoning_effort": effort,
                    "enable_thinking": budget > 0,
                    "temperature": sampling["temperature"],
                    "top_p": sampling["top_p"],
                },
            }

            def chunk(delta, finish=None):
                if stream:
                    self.event(
                        dict(
                            base,
                            object="chat.completion.chunk",
                            choices=[
                                {"index": 0, "delta": delta, "finish_reason": finish}
                            ],
                        )
                    )

            trace = data.get("include_reasoning", self.headers.get("X-QALT-Include-Reasoning") == "1")
            if not isinstance(trace, bool):
                raise ValueError("include_reasoning must be boolean")
            reasoning = data.get("reasoning")
            exclude = isinstance(reasoning, dict) and reasoning.get("exclude") is True
            result = chat.Result(
                model.tok, allowed, chunk,
                trace=trace and requested_budget > 0 and not exclude,
                stop_sequences=stops,
            )

            def emit(token):
                # Leave the HTTP status open until the first successful prediction.
                if stream and not self.streaming:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.streaming = True
                    chunk({"role": "assistant", "content": ""})
                result.add(token)

            original = model.width
            try:
                model.width = width
                output, s = model.generate(
                    ids,
                    limit,
                    mtp or flash,
                    budget=budget,
                    prefix_cache=cache,
                    emit=emit,
                    **(sampling if sampling["temperature"] > 0 or sampling["repetition_penalty"] > 1 else {}),
                    **({"stop_when": lambda out: result.stop_matched} if stops else {}),
                )
            finally:
                model.width = original
            msg, finish = result.finish(output[-1] == 2, kind, emit_calls=False)
            if finish == "tool_calls":
                calls = msg["tool_calls"]
                if chat.is_cross_turn_tool_loop(data["messages"], calls):
                    del msg["tool_calls"]
                    finish = "stop"
                    if not msg["content"]:
                        msg["content"] = "Stopped a repeated tool-call loop."
                        chunk({"content": msg["content"]})
                else:
                    result.emit_calls(calls)
            cached = s["cached_tokens"]
            usage = {
                "prompt_tokens": len(ids),
                "prompt_tokens_details": {"cached_tokens": cached},
                "completion_tokens": len(output),
                "completion_tokens_details": {"reasoning_tokens": result.reasoning},
                "total_tokens": len(ids) + len(output),
            }
            timing = dict(
                s,
                prompt_per_second=s["pp"],
                predicted_per_second=s["tg"],
                prompt_n=max(0, len(ids) - cached),
                cache_n=cached,
                draft_n=s.get("draft_n", s.get("drafts", 0)),
                draft_n_accepted=s.get("draft_n_accepted", s.get("accepted", 0)),
                ttft_ms=s.get("ttft_ms", s.get("prompt_s", 0) * 1000),
                repeat_breaker=s.get("repeat_breaker", False),
                phrase_recovered=s.get("phrase_recovered", False),
                backend="qalt-native",
                tensor_prefill=model.fast,
                mtp=mtp,
                dflash2=flash,
                draft_width=width if flash else None,
            )
            print(
                f"Nano {len(ids)} in {len(output)} out · {s['pp']:.1f} PP {s['tg']:.1f} TG · {finish}",
                flush=True,
            )
            if stream:
                chunk({}, finish)
                if opts.get("include_usage"):
                    self.event(
                        dict(
                            base,
                            object="chat.completion.chunk",
                            choices=[],
                            usage=usage,
                            timings=timing,
                        )
                    )
                self.wfile.write(b"data: [DONE]\n\n")
            else:
                self.send_json(
                    dict(
                        base,
                        object="chat.completion",
                        choices=[{"index": 0, "message": msg, "finish_reason": finish}],
                        usage=usage,
                        timings=timing,
                    )
                )
        except (
            KeyError,
            IndexError,
            ValueError,
            TypeError,
            AttributeError,
            RecursionError,
        ) as e:
            self.fail(e, 400)
        except (ConnectionError, TimeoutError):
            pass
        except NonFiniteLogits as e:
            self.fail(e, 500, "non_finite_logits")
        except SamplingUnavailable as e:
            self.fail(e, 500)
        except RuntimeError as e:
            self.fail(e, 500)
            raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18196)
    ap.add_argument("--model-path", help="target GGUF (NANO_MODEL_PATH)")
    ap.add_argument("--mtp-path", help="MTP head GGUF (NANO_MTP_PATH)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--no-mtp", action="store_true")
    mode.add_argument("--dflash2", action="store_true")
    ap.add_argument("--draft-width", type=int, choices=(1, 3, 7))
    ap.add_argument("--exact-prefill", action="store_true")
    args = ap.parse_args()
    if args.draft_width and not args.dflash2:
        ap.error("--draft-width requires --dflash2")
    model = Engine(
        mtp=not args.no_mtp,
        flash=args.dflash2,
        fast=not args.exact_prefill,
        model_path=args.model_path,
        mtp_path=args.mtp_path,
    )
    model.width = args.draft_width or 1
    print(
        f"QALT Native · {model.context_length} · 2 x SM86 · MTP",
        model.mtp,
        "DFlash-2",
        model.flash,
        "TC prefill",
        model.fast,
        flush=True,
    )
    with HTTPServer((args.host, args.port), Handler) as server:
        server.model = model
        server.vram_key = (
            os.environ.get("QALT_VRAM_KEY", "") if args.host == "127.0.0.1" else ""
        )
        print(f"Listening on http://{args.host}:{args.port}/v1", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
