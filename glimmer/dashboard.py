"""Optional web console for Glimmer. Only the API thread touches CUDA."""

import json
import os
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import ThreadingHTTPServer
from pathlib import Path

from .bench_center import Center
from .performance import Performance, live_lanes
from .reasoning import DEFAULT_EFFORT, EFFORTS

# Reuse the existing QALT console, Windows sensors and telemetry schema.
SRC = Path(__file__).resolve().parents[1] / "src"
MIN_FREE_MIB = 21504
if sys.platform == "win32":
    sys.path.insert(0, str(SRC))
    try:
        from src.server import DiskCounters, Telemetry, free_vram_mib
    finally:
        sys.path.pop(0)
else:
    # The packaged INT4 server need not ship src.server or its Win32 sensors.
    _GPU_FIELDS = {
        "name": "name",
        "util_pct": "utilization.gpu",
        "mem_util_pct": "utilization.memory",
        "vram_used_mib": "memory.used",
        "vram_total_mib": "memory.total",
        "vram_free_mib": "memory.free",
        "temp_c": "temperature.gpu",
        "power_w": "power.draw",
        "power_limit_w": "power.limit",
        "clock_mhz": "clocks.gr",
    }

    def _gpu_sample(device_index):
        values = dict.fromkeys(_GPU_FIELDS)
        try:
            row = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={device_index}",
                    "--query-gpu=" + ",".join(_GPU_FIELDS.values()),
                    "--format=csv,noheader,nounits",
                ],
                timeout=2,
                text=True,
                stderr=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return values
        for key, field in zip(values, row.strip().split(",")):
            try:
                values[key] = field.strip() if key == "name" else float(field)
            except ValueError:
                pass  # Some laptop sensors report N/A.
        return values

    def free_vram_mib(device_index=0):
        return int(_gpu_sample(device_index)["vram_free_mib"] or 0)

    class Telemetry:
        def init_monitor(self, auto_load, idle_unload_min):
            self.started = self.last_activity_ts = time.perf_counter()
            self.power = {"auto_load": auto_load, "idle_unload_min": idle_unload_min}
            self.gpu = dict.fromkeys(_GPU_FIELDS)
            self.host = dict.fromkeys(
                ("ram_used_mib", "ram_total_mib", "ram_pct", "cpu_pct")
            )
            self.nvme = {
                "drives": [],
                "total_read_mb_s": None,
                "total_write_mb_s": None,
                "peak_read_mb_s": None,
            }
            self.series = deque(maxlen=60)
            self.active = self.last_unload_reason = None

        def monitor(self, stop):
            while not stop.is_set():
                gpu = _gpu_sample(self.device_index)
                total, used = gpu["vram_total_mib"], gpu["vram_used_mib"]
                pct = (
                    round(100 * used / total, 2) if total and used is not None else None
                )
                with self.lock:
                    self.gpu = gpu
                    self.series.append(
                        {
                            "t": time.time(),
                            "gpu_util": gpu["util_pct"],
                            "vram_pct": pct,
                            "temp_c": gpu["temp_c"],
                            "ram_pct": None,
                            "cpu_pct": None,
                            "nvme_read_mb_s": None,
                        }
                    )
                stop.wait(1)

        def configure_power(self, changes):
            with self.lock:
                self.power.update(changes)

        def snapshot(self):
            now = time.perf_counter()
            engine = dict(self.engine, **self.power)
            remaining = None
            if self.power["idle_unload_min"] and engine.get("state") == "idle":
                remaining = max(
                    0,
                    self.power["idle_unload_min"] * 60 - (now - self.last_activity_ts),
                )
            engine.update(
                uptime_s=round(now - self.started, 2),
                idle_remaining_s=remaining,
                last_unload_reason=self.last_unload_reason,
                ctx_used_pct=round(
                    100 * engine.get("cached_tokens", 0) / engine["ctx"], 3
                ),
            )
            return {
                "engine_name": "QALT",
                "engine": engine,
                "gpu": self.gpu,
                "host": self.host,
                "nvme": self.nvme,
                "active": dict(self.active, elapsed_s=now - self.turn_start)
                if self.active
                else None,
                "series": list(self.series),
                "recent_turns": list(self.turns),
                "kv_slots": [],
                "snapshot_count": 0,
            }

        def begin(self, source, count, start):
            self.turn_start = start
            self.engine["state"] = "prefilling"
            self.active = {
                "source": source,
                "prompt_tokens": count,
                "cached_tokens": 0,
                "new_tokens": count,
                "generated_tokens": 0,
                "phase": "prefilling",
                "ttft_s": None,
                "live_decode_tok_s": 0,
            }

        def prefix(self, cached):
            with self.lock:
                self.active.update(
                    cached_tokens=cached,
                    new_tokens=self.active["prompt_tokens"] - cached,
                )
                self.engine["cached_tokens"] = cached

        def token(self, i, first, now, thinking):
            with self.lock:
                self.engine.update(
                    state="generating", cached_tokens=self.active["prompt_tokens"] + i
                )
                self.active.update(
                    phase="generating",
                    generated_tokens=i + 1,
                    ttft_s=first - self.turn_start,
                    live_decode_tok_s=i / (now - first) if i and now > first else 0,
                )


def tailnet_identity():
    """Read the local node's HTTPS name and account, never expose the login to JS."""
    exe = (
        Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        / "Tailscale/tailscale.exe"
    )
    if sys.platform != "win32":
        exe = Path("/usr/bin/tailscale")
    raw = subprocess.check_output(
        [exe, "status", "--json"],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
        self.runtime = runtime
        self.performance = Performance(model, history)
        self.turns = self.performance.turns
        self.device_index = getattr(runtime, "device", 0)
        if sys.platform == "win32":
            self.drives = [(weights.resolve().drive, 100)]
            self.nvme = DiskCounters.empty(self.drives)
        self.engine = {
            "name": "QALT",
            "model": model,
            "arch": "glimmer",
            "quant": "INT4" if getattr(runtime, "backend", None) == "int4" else "NVFP4",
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
            data["usage"] = self.performance.usage.snapshot()
            # Copy CPU counters only. No device queries, requests or generated text.
            engine = getattr(self.runtime, "engine", None)
            gpu = getattr(engine, "g", None)
            phase = getattr(gpu, "latest_phase", None)
            data["gpu_phase"] = dict(phase) if isinstance(phase, dict) else {}
            data["lanes"] = live_lanes(engine)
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
        self.center = Center(self)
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

    def show_usage_tray(self):
        try:
            from src.tray import UsageTray

            UsageTray(self).run()
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            print(f"Usage tray unavailable ({type(exc).__name__}).", file=sys.stderr)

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
        if sys.platform == "win32" and os.environ.get("QALT_USAGE_TRAY") == "1":
            threading.Thread(target=self.show_usage_tray, daemon=True).start()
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

    def finish(self, stats, reason, calls, *, active=None):
        t = self.telemetry
        if active is None:
            active = t.active
        proposed, accepted = stats["proposed"], stats["accepted"]
        steps = stats["steps"]
        turn = {
            "ts": time.time(),
            "source": active["source"],
            "reasoning_effort": active["reasoning_effort"],
            "effort_source": active["effort_source"],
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
            "batch_size": stats.get("batch_size", 1),
            "lookup_steps": stats["lookup_steps"],
            "fused_steps": stats["fused_steps"],
            "verify_widths": {
                str(w): stats.get("verify_widths", {}).get(w, 0)
                for w in (16, 12, 8, 4)
                if w != 4 or stats.get("verify_widths", {}).get(w)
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
            busy = (
                self.center.running
                or self.pending is not None
                or t.engine["state"]
                not in (
                    "idle",
                    "standby",
                )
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
        if path == "/api/bench/start":
            if set(body) != {"mode"}:
                return request.reply(400, {"error": "mode"})
            return request.reply(*self.center.start(body["mode"]))
        if (
            path in ("/api/model/load", "/v1/chat/completions")
            and rt.engine is None
            and (
                free := (
                    free_vram_mib()
                    if sys.platform == "win32"
                    else free_vram_mib(self.telemetry.device_index)
                )
            )
            < MIN_FREE_MIB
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
            rt.reset_kv()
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
            "/api/windows-login",
            "/api/releases",
            "/api/bench/start",
            "/api/bench/cancel",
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

    def releases(self, payload):
        if self.server.server_port != self.server.dashboard.port:
            return self.reply(403, {"error": "Local dashboard only"})
        from zipfile import BadZipFile

        from .releases import manage

        if set(payload) - {"action", "tag"} or not isinstance(
            payload.get("action"), str
        ):
            return self.reply(400, {"error": "Invalid operation"})
        try:
            data = manage(payload["action"], payload.get("tag"))
        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            SyntaxError,
            BadZipFile,
        ):
            return self.reply(
                409, {"error": "Release check failed or incompatible kit"}
            )
        return self.reply(200, data)

    def windows_login(self, payload=None):
        if self.server.server_port != self.server.dashboard.port:
            return self.reply(403, {"error": "Local dashboard only"})
        from .windows_login import configure

        try:
            status = configure(payload)
        except ValueError:
            return self.reply(400, {"error": "Invalid startup options"})
        except OSError:
            return self.reply(409, {"error": "Check the Windows startup entry"})
        return self.reply(200, status)

    def do_GET(self):
        if not self.allowed():
            return self.reply(403, {"error": "Dashboard access denied"})
        path, _, query = self.path.partition("?")
        if path == "/api/windows-login":
            return self.windows_login()
        if path == "/api/status":
            return self.reply(200, self.server.dashboard.telemetry.snapshot(query))
        center = self.server.dashboard.center
        if path == "/api/bench/status":
            return self.reply(200, center.status())
        if path == "/api/bench/history":
            return self.reply(200, {"runs": center.records()})
        if path in ("/api/bench/result", "/api/bench/html", "/api/bench/tokspeed"):
            try:
                data = center.detail(query)
                if path == "/api/bench/tokspeed":
                    from .tokspeed import export

                    return self.reply(200, export(data))
                if path == "/api/bench/html":
                    from .quality_report import render_html

                    return self.reply(200, {"html": render_html(data)})
                return self.reply(200, data)
            except (OSError, ValueError, KeyError, TypeError):
                return self.reply(404, {"error": "Result unavailable"})
        if path not in ("/", "/chat", "/benchmark", "/benchmark/speed", "/flow"):
            return self.reply(404, {"error": "Unknown route"})
        if path == "/benchmark/speed":
            from .speedcheck import PROMPTS

            document = (SRC / "speed.html").read_text(encoding="utf-8")
            document = document.replace(
                "__QALT_PROMPTS__", json.dumps(PROMPTS).replace("<", "\\u003c")
            )
        else:
            # One console, one telemetry poller, including old /flow bookmarks.
            document = (SRC / "chat.html").read_text(encoding="utf-8")
            fragment = Path(__file__).with_name("center.html").read_text("utf8")
            document = document.replace("</body>", fragment + "\n</body>")
        raw = document.replace("<script>", f'<script nonce="{self.nonce}">').encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)
        self.close_connection = True

    def _discard_small_body(self):
        # Windows can reset a socket closed with unread POST data before
        # the client receives the status line. Never parse rejected content.
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or "Transfer-Encoding" in self.headers:
            return
        length = lengths[0]
        if not (length.isascii() and 1 <= len(length) <= 4 and length.isdigit()):
            return
        remaining = int(length)
        if not 0 < remaining <= 4096:
            return
        original = self.connection.gettimeout()
        deadline = time.monotonic() + 0.2
        try:
            while remaining:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    break
                self.connection.settimeout(timeout)
                part = self.rfile.read1(remaining)
                if not part:
                    break
                remaining -= len(part)
        except OSError:
            pass
        finally:
            self.connection.settimeout(original)

    def do_POST(self):
        allowed = self.allowed()
        if not allowed or self.path not in self.routes or self.path == "/api/reset-kv":
            self._discard_small_body()
        if not allowed:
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
        if self.path == "/api/bench/cancel":
            if set(payload) != {"id"}:
                return self.reply(400, {"error": "id"})
            return self.reply(*self.server.dashboard.center.cancel(payload["id"]))
        if self.path == "/api/releases":
            return self.releases(payload)
        if self.path == "/api/windows-login":
            return self.windows_login(payload)
        if (
            self.path == "/v1/chat/completions"
            and self.headers.get("X-QALT-Client") == "speedcheck"
        ):
            self.source = "soak"
        self.server.dashboard.submit(self, payload)
