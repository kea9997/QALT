"""Loopback, one request at a time, text-only greedy QALT server."""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

if __package__:
    from .engine import Engine
else:
    from engine import Engine

alias = "mistral-5-nano-uncensored"


class Handler(BaseHTTPRequestHandler):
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
                    "max_context": 131072,
                }
            )
        if self.path == "/v1/models":
            return self.send_json({"object": "list", "data": [{"id": alias, "object": "model"}]})
        if self.path == "/props":
            return self.send_json({"default_generation_settings": {"n_ctx": 131072}})
        self.send_error(404)

    def do_POST(self):
        model = self.model
        if self.path != "/v1/chat/completions":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2097152:
                raise ValueError("invalid body length")
            data = json.loads(self.rfile.read(length))
            if (
                not isinstance(data, dict)
                or data.get("stream")
                or data.get("tools")
                or data.get("temperature", 0) != 0
            ):
                raise ValueError("only nonstreaming text at temperature 0 is supported")
            if data.get("model", alias) != alias:
                raise ValueError("unknown model")
            messages = data["messages"]
            if not isinstance(messages, list) or any(
                not isinstance(m, dict) or not isinstance(m.get("content"), str) for m in messages
            ):
                raise ValueError("expected a list of text messages")
            ids = model.tok.chat(messages)
            limit = int(data.get("max_tokens", 4096))
            budget = max(0, min(int(data.get("reasoning_budget_tokens", 1024)), limit // 3))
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
            original = model.width
            try:
                model.width = width
                output, s = model.generate(
                    ids, limit, mtp or flash, budget=budget, prefix_cache=cache
                )
            finally:
                model.width = original
            answer = model.tok.decode(output).removesuffix("</s>").split("[/THINK]")[-1].strip()
            if answer.startswith("[THINK]"):
                answer = ""
            if not answer:
                raise ValueError("no visible answer within token budget")
            record = {
                "id": "native-" + str(time.time_ns()),
                "object": "chat.completion",
                "created": int(time.time()),
                "model": alias,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": answer},
                        "finish_reason": "stop" if output[-1] == 2 else "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": len(ids),
                    "prompt_tokens_details": {"cached_tokens": s["cached_tokens"]},
                    "completion_tokens": len(output),
                    "total_tokens": len(ids) + len(output),
                },
                "timings": dict(
                    s,
                    prompt_per_second=s["pp"],
                    predicted_per_second=s["tg"],
                    backend="qalt-native",
                    tensor_prefill=model.fast,
                    mtp=mtp,
                    dflash2=flash,
                    draft_width=width if flash else None,
                ),
            }
            self.send_json(record)
        except (KeyError, IndexError, ValueError, TypeError, AttributeError) as e:
            self.send_json({"error": str(e)}, 400)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except RuntimeError as e:
            self.send_json({"error": str(e)}, 500)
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
        "QALT Native · 131072 · 2 x SM86 · MTP",
        model.mtp,
        "DFlash-2",
        model.flash,
        "TC prefill",
        model.fast,
        flush=True,
    )
    with HTTPServer((args.host, args.port), Handler) as server:
        server.model = model
        server.serve_forever()


if __name__ == "__main__":
    main()
