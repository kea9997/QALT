"""Optional Windows console for Glimmer. Only the API thread touches CUDA."""

import json
import os
import subprocess
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

from .performance import Performance
from .reasoning import DEFAULT_EFFORT, EFFORTS

# Reuse the existing QALT console, Windows sensors and telemetry schema.
SRC = Path(__file__).resolve().parents[1] / "src"
MIN_FREE_MIB = 21504
sys.path.insert(0, str(SRC))
try:
    from src.server import DiskCounters, Telemetry, free_vram_mib
finally:
    sys.path.pop(0)


def tailnet_identity():
    """Read the local node's HTTPS name and account, never expose the login to JS."""
    exe = (
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Tailscale/tailscale.exe"
    )
    raw = subprocess.check_output(
        [exe, "status", "--json"],
        creationflags=subprocess.CREATE_NO_WINDOW,
        stderr=subprocess.DEVNULL,
        timeout=5,
    )
    data = json.loads(raw)
    node = data["Self"]
    host = node["DNSName"].rstrip(".").lower()
    login = data["User"][str(node["UserID"])]["LoginName"]
    if data["BackendState"] != "Running" or not host or not login or node.get("Tags"):
        raise ValueError("No personal Tailscale identity")
    return host, login


class GlimmerTelemetry(Telemetry):
    def __init__(self, runtime, model, weights, history=None):
        self.init_monitor(True, runtime.idle / 60)
        self.lock = threading.RLock()
        self.performance = Performance(model, history)
        self.turns = self.performance.turns
        self.drives = [(weights.resolve().drive, 100)]
        self.nvme = DiskCounters.empty(self.drives)
        self.engine = {
            "name": "QALT",
            "model": model,
            "arch": "glimmer",
            "quant": "NVFP4",
            "reasoning_efforts": EFFORTS,
            "default_effort": DEFAULT_EFFORT,
            "vram_guard_mib": MIN_FREE_MIB,
            "ctx": runtime.ctx,
            "snapshot_available": False,
            "total_experts": 0,
        }

    def snapshot(self, query=""):
        with self.lock:
            data = super().snapshot()
            data["cumulative"] = self.performance.summary()
            revision = str(self.turns[-1]["ts"]) if self.turns else "empty"
            data["revision"] = revision
            if query == "since=" + revision:
                del data["recent_turns"]
            return data


class Dashboard:
    def __init__(self, runtime, model, weights, handler, port, tailnet, history=None):
        self.runtime = runtime
        self.model = model
        self.stop = threading.Event()
        self.identity = None
        self.tailnet = tailnet
        self.pending = None
        self.generation = 0
        self.telemetry = GlimmerTelemetry(runtime, model, weights, history)
        runtime.on_unload = self.reset_measurements
        self.sync()

        class WebHandler(Web, handler):
            pass

        self.servers = []
        try:
            for bind in [port, tailnet] if tailnet else [port]:
                http = ThreadingHTTPServer(("127.0.0.1", bind), WebHandler)
                self.servers.append(http)
                http.runtime = runtime
                http.dashboard = self
        except (OSError, OverflowError):
            for http in self.servers:
                http.server_close()
            raise
        self.port = self.servers[0].server_port

    def start(self):
        def check_identity():
            while not self.stop.is_set():
                try:
                    self.identity = tailnet_identity()
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    subprocess.SubprocessError,
                ):
                    self.identity = None
                self.stop.wait(60 if self.identity else 10)

        if self.tailnet:
            threading.Thread(target=check_identity, daemon=True).start()
        threading.Thread(
            target=self.telemetry.monitor, args=(self.stop,), daemon=True
        ).start()
        for http in self.servers:
            threading.Thread(target=http.serve_forever, daemon=True).start()
        print(f"QALT dashboard http://127.0.0.1:{self.port}/", flush=True)

    def close(self):
        self.telemetry.performance.flush()
        self.stop.set()
        for http in self.servers:
            http.shutdown()
            http.server_close()

    def sync(self):
        rt, t = self.runtime, self.telemetry
        loaded = rt.engine is not None
        with t.lock:
            self.generation += 1
            t.active = None
            t.last_activity_ts = time.perf_counter() - (time.monotonic() - rt.last)
            reason = getattr(rt, "last_unload_reason", None)
            t.last_unload_reason = reason if isinstance(reason, str) else None
            assistant = getattr(rt, "assistant", None)
            t.engine.update(
                state="idle" if loaded else "standby",
                loaded=loaded,
                cached_tokens=len(rt.engine.previous) if loaded else 0,
                warm_sleep=bool(
                    getattr(rt, "warm_snapshot", None) is not None and not loaded
                ),
                assistant=assistant.name if isinstance(assistant, Path) else None,
            )

    def reset_measurements(self):
        t = self.telemetry
        with t.lock:
            t.performance.reset()
            t.series.clear()
            self.sync()

    def transition(self, phase):
        with self.telemetry.lock:
            self.telemetry.engine["state"] = phase

    def begin(self, source, count, effort, effort_source):
        t = self.telemetry
        self.first = None
        with t.lock:
            t.begin(source, count, time.perf_counter())
            t.active.update(reasoning_effort=effort, effort_source=effort_source)
            t.engine["loaded"] = True

    def prefix(self, cached):
        self.telemetry.prefix(cached)

    def progress(self, count):
        now = time.perf_counter()
        if self.first is None:
            self.first = now
        if count == 1 or now > self.first:
            self.telemetry.token(count - 1, self.first, now, False)

    def finish(self, stats, reason, calls):
        t = self.telemetry
        proposed, accepted = stats["proposed"], stats["accepted"]
        steps = stats["steps"]
        turn = {
            "ts": time.time(),
            "source": t.active["source"],
            "reasoning_effort": t.active["reasoning_effort"],
            "effort_source": t.active["effort_source"],
            "finish_reason": reason,
            "tool_calls": calls,
            "prompt_tokens": stats["prompt"],
            "completion_tokens": stats["generated"],
            "cached_tokens": stats["cached"],
            "host_action": stats.get("host_action"),
            "host_bytes": stats.get("host_bytes", 0),
            "host_ms": stats.get("host_ms", 0),
            "new_tokens": stats["prompt"] - stats["cached"],
            "prefill_tok_s": stats["pp"],
            "decode_tok_s": stats["tg"],
            "ttft_s": stats["ttft"],
            "draft_n": proposed,
            "draft_accepted": accepted,
            "spec_steps": steps,
            "spec_tok_per_step": (stats["generated"] - 1) / steps if steps else None,
            "acceptance_pct": 100 * accepted / proposed if proposed else None,
            "lookup_steps": stats["lookup_steps"],
            "fused_steps": stats["fused_steps"],
            "verify_widths": {
                str(w): stats.get("verify_widths", {}).get(w, 0) for w in (16, 12, 8)
            },
        }
        with t.lock:
            t.performance.add(turn, stats.get("prefill_s"), stats.get("decode_s"))
        return turn

    def submit(self, request, payload):
        # Never queue a destructive action behind another client's generation.
        done = threading.Event()
        t = self.telemetry
        with t.lock:
            busy = self.pending is not None or t.engine["state"] not in (
                "idle",
                "standby",
            )
            if not busy:
                self.pending = (request, payload, done, self.generation)
        if busy:
            return request.reply(409, {"error": "Busy"})
        while not done.wait(0.5):
            if self.stop.is_set():
                return

    def poll(self):
        """Called on the CUDA owner thread between private API requests."""
        if not self.pending:
            return
        request, payload, done, generation = self.pending
        try:
            if generation != self.generation:
                return request.reply(409, {"error": "State changed"})
            self.execute(request, payload)
        except (ConnectionError, TimeoutError):
            # Client disconnected. Do not let a socket error stop the shared API.
            pass
        except Exception as exc:  # noqa: BLE001 - isolate the optional console from the API loop
            print(
                "Dashboard request failed:",
                type(exc).__name__,
                file=sys.stderr,
                flush=True,
            )
            try:
                request.reply(500, {"error": "Dashboard request failed"})
            except OSError:
                pass
        finally:
            self.sync()
            with self.telemetry.lock:
                self.pending = None
            done.set()

    def execute(self, request, body):
        rt = self.runtime
        path = request.path
        if (
            path in ("/api/model/load", "/v1/chat/completions")
            and rt.engine is None
            and (free := free_vram_mib()) < MIN_FREE_MIB
        ):
            return request.reply(
                503,
                {
                    "error": {
                        "code": "insufficient_vram",
                        "message": f"{free} MiB free. Glimmer requires at least 21 GiB.",
                    }
                },
            )
        if path == "/v1/chat/completions":
            return request.chat(body)
        if path == "/api/model/load":
            if body.get("model", self.model) != self.model:
                return request.reply(400, {"error": "Unknown model"})
            self.transition("loading")
            rt.load()
        elif path == "/api/model/unload":
            self.transition("unloading")
            rt.unload()
        elif path == "/api/reset-kv":
            if rt.engine is not None:
                rt.engine.clear_prefix()
        elif path == "/api/config":
            minutes = body.get("idle_unload_min")
            if (
                set(body) != {"idle_unload_min"}
                or type(minutes) is not int
                or minutes not in (0, 5, 15, 20, 30, 60)
            ):
                return request.reply(400, {"error": "Invalid idle time"})
            rt.idle = minutes * 60
            self.telemetry.configure_power({"idle_unload_min": minutes})
        else:
            return request.reply(404, {"error": "Unknown route"})
        rt.last = time.monotonic()
        request.reply(
            200, {"cached_tokens": len(rt.engine.previous) if rt.engine else 0}
        )


class Web:
    """Only same-origin web actions. No key, generic proxy, tools or prompt logs."""

    source = "web"
    timeout = 15
    routes = frozenset(
        (
            "/v1/chat/completions",
            "/api/model/load",
            "/api/model/unload",
            "/api/config",
            "/api/reset-kv",
        )
    )

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; img-src 'self' data:; "
            "style-src 'unsafe-inline'; script-src 'nonce-"
            + self.nonce
            + "'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'",
        )
        super().end_headers()

    def setup(self):
        super().setup()
        self.nonce = os.urandom(18).hex()

    def allowed(self):
        board = self.server.dashboard
        host = self.headers.get("Host", "").lower()
        if len(self.headers.get_all("Host", [])) != 1:
            return False
        if self.server.server_port == board.port:
            if host not in {f"127.0.0.1:{board.port}", f"localhost:{board.port}"}:
                return False
            if any(
                h in self.headers
                for h in ("X-Forwarded-For", "Tailscale-User-Login", "Forwarded")
            ):
                return False
            origin = "http://" + host
        else:
            identity = board.identity
            if (
                not identity
                or host != identity[0]
                or self.headers.get_all("Tailscale-User-Login") != [identity[1]]
            ):
                return False
            origin = "https://" + host
        origins = self.headers.get_all("Origin", [])
        return origins == [origin] if self.command == "POST" or origins else True

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "Dashboard access denied"})
        path, _, query = self.path.partition("?")
        if path == "/api/status":
            return self.reply(200, self.server.dashboard.telemetry.snapshot(query))
        if path not in ("/", "/chat"):
            return self.reply(404, {"error": "Unknown route"})
        document = (SRC / "chat.html").read_text(encoding="utf-8")
        raw = document.replace("<script>", f'<script nonce="{self.nonce}">').encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def do_POST(self):
        if not self.allowed():
            return self.reply(403, {"error": "Dashboard access denied"})
        if self.path not in self.routes:
            return self.reply(404, {"error": "Unknown route"})
        try:
            payload = {} if self.path == "/api/reset-kv" else self.read_json()
            if not isinstance(payload, dict):
                raise TypeError
            if self.path == "/v1/chat/completions" and (
                payload.get("stream") is not True or payload.get("tools")
            ):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            return self.reply(400, {"error": "Invalid dashboard request"})
        self.server.dashboard.submit(self, payload)
