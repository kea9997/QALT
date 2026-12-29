"""Authenticated loopback pool for independent QALT Glimmer workers."""

import argparse
import hashlib
import http.client
import json
import os
import secrets
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent_tools import load_unique_json

LOCAL = "127.0.0.1"
MAX_BODY = 16 * 1024 * 1024
NETWORK = (OSError, http.client.HTTPException)
BAD_BACKEND = NETWORK + (ValueError, KeyError, TypeError, AttributeError)


def token(value):
    if not (
        value.isascii()
        and value.isprintable()
        and len(value) >= 24
        and value.strip() == value
    ):
        raise ValueError(
            "Set QALT_API_KEY to a random printable ASCII key (24+ characters)"
        )
    return "Bearer " + value


def get_json(port, path, auth=None, timeout=1):
    conn = http.client.HTTPConnection(LOCAL, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Authorization": auth} if auth else {})
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError(f"Worker returned HTTP {res.status}")
        data = json.loads(res.read(2**21))
        if not isinstance(data, dict):
            raise TypeError("Expected an object")
        return data
    finally:
        conn.close()


@dataclass(frozen=True)
class Worker:
    port: int
    device: int
    model: str
    ctx: int

    @classmethod
    def discover(cls, port, auth=None, timeout=1):
        data = get_json(port, "/health", timeout=timeout)
        if data.get("service") != "qalt-native" or data.get("status") != "ok":
            raise ValueError("Expected a QALT Glimmer worker")
        info = get_json(port, "/v1/models", auth)
        if not any(m.get("id") == data["model"] for m in info["data"]):
            raise ValueError("Worker model mismatch")
        return cls(port, int(data["device"]), data["model"], int(data["max_context"]))

    def state(self):
        try:
            health = get_json(self.port, "/health", timeout=0.45)
            if (
                health.get("service") != "qalt-native"
                or health.get("status") != "ok"
                or (
                    health.get("model"),
                    health.get("device"),
                    health.get("max_context"),
                )
                != (self.model, self.device, self.ctx)
            ):
                return "offline"
            metrics = get_json(self.port, "/metrics", timeout=0.75)
            if metrics["engine"]["model"] != self.model:
                return "offline"
            live = metrics["live"]
            if live.get("queued") or live["state"] not in ("idle", "unloaded"):
                return "busy"
            return "ready" if health.get("loaded") else "cold"
        except BAD_BACKEND:
            return "offline"


class Busy(Exception):
    pass


class Pool:
    """One active stream per worker. Never hold the condition during network I/O."""

    def __init__(self, workers, timeout=30, waiting=4):
        self.workers = tuple(workers)
        if not self.workers or len({(w.model, w.ctx) for w in workers}) != 1:
            raise ValueError("Workers must share a model ID and context limit")
        if len({w.device for w in workers}) != len(workers) or len(
            {w.port for w in workers}
        ) != len(workers):
            raise ValueError("Use distinct ports and GPU devices")
        self.model, self.ctx = workers[0].model, workers[0].ctx
        self.lock = threading.Condition()
        self.in_use = set()
        self.last = {w: 0 for w in workers}
        self.sessions = OrderedDict()
        self.timeout = timeout
        self.waiting = threading.BoundedSemaphore(len(workers) + waiting)

    def states(self):
        with self.lock:
            taken = self.in_use.copy()
        return {w: "busy" if w in taken else w.state() for w in self.workers}

    @contextmanager
    def reserve(self, session=""):
        if not self.waiting.acquire(blocking=False):
            raise Busy
        lease = None
        try:
            deadline = time.monotonic() + self.timeout
            while True:
                states = self.states()
                with self.lock:
                    free = [
                        w
                        for w, state in states.items()
                        if state in ("ready", "cold") and w not in self.in_use
                    ]
                    if free:
                        previous = self.sessions.get(session)
                        lease = min(
                            free,
                            key=lambda w: (
                                states[w] == "cold",
                                w != previous,
                                self.last[w],
                            ),
                        )
                        self.in_use.add(lease)
                        self.last[lease] = time.monotonic()
                        break
                    if not self.in_use and all(s == "offline" for s in states.values()):
                        raise ConnectionError("No matching worker")
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise Busy
                    self.lock.wait(min(remaining, 0.25))
            yield lease
        finally:
            with self.lock:
                if lease:
                    self.in_use.remove(lease)
                    self.lock.notify_all()
            self.waiting.release()

    def remember(self, session, worker):
        if session:
            with self.lock:
                self.sessions[session] = worker
                self.sessions.move_to_end(session)
                if len(self.sessions) > 256:
                    self.sessions.popitem(last=False)


class Gateway(ThreadingHTTPServer):
    def __init__(self, port, pool, key, upstream_key=""):
        self.auth = token(key).encode()
        self.worker_auth = token(upstream_key) if upstream_key else None
        self.pool = pool
        super().__init__((LOCAL, port), Handler)


class Handler(BaseHTTPRequestHandler):
    timeout = 30

    def log_message(self, *_):
        pass

    def reply(self, status, data):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message}})

    def allowed(self):
        values = self.headers.get_all("Authorization", [])
        if (
            self.headers.get_all("Origin")
            or len(values) != 1
            or not secrets.compare_digest(values[0].encode(), self.server.auth)
        ):
            self.error(401, "Local authorization required")
            return False
        return True

    def do_GET(self):
        if not self.allowed():
            return
        if self.path not in ("/health", "/v1/models"):
            return self.error(404, "Unknown route")
        pool = self.server.pool
        states = pool.states()
        free = sum(s in ("ready", "cold") for s in states.values())
        count = sum(s != "offline" for s in states.values())
        if self.path == "/health":
            return self.reply(
                200 if count else 503,
                {
                    "service": "qalt-pool",
                    "model": pool.model,
                    "workers": [
                        {"device": w.device, "state": s} for w, s in states.items()
                    ],
                },
            )
        if not count:
            return self.error(503, "No matching worker")
        self.reply(
            200,
            {
                "object": "list",
                "data": [
                    {
                        "id": pool.model,
                        "object": "model",
                        "owned_by": "qalt",
                        "total_slots": count,
                        "available_slots": free,
                        "busy": not free,
                        "context_length": pool.ctx,
                        "max_model_len": pool.ctx,
                    }
                ],
            },
        )

    def do_POST(self):
        if not self.allowed():
            return
        if self.path != "/v1/chat/completions":
            return self.error(404, "Unknown route")
        lengths = self.headers.get_all("Content-Length", [])
        if (
            self.headers.get_all("Transfer-Encoding")
            or len(lengths) != 1
            or not lengths[0].isascii()
            or not lengths[0].isdigit()
            or len(lengths[0]) > 9
            or not 0 < int(lengths[0]) <= MAX_BODY
        ):
            return self.error(413, "Expected a bounded request")
        if self.headers.get_content_type() != "application/json":
            return self.error(415, "Expected JSON")
        body = self.rfile.read(int(lengths[0]))
        if len(body) != int(lengths[0]):
            return
        pool = self.server.pool
        try:
            req = load_unique_json(body)
            if not isinstance(req, dict) or req.get("model", pool.model) != pool.model:
                raise ValueError
        except (ValueError, RecursionError):
            return self.error(400, "Invalid JSON or model")
        label = self.headers.get("X-QALT-Session", "")
        if (
            len(label) > 256
            or len(self.headers.get_all("X-QALT-Session", [])) > 1
            or (label and not label.isprintable())
        ):
            return self.error(400, "Invalid session label")
        session = hashlib.sha256(label.encode()).digest() if label else None
        self.started = False
        try:
            with pool.reserve(session) as worker:
                self.forward(worker, body, session)
        except Busy:
            self.error(429, "All QALT workers are busy")
        except NETWORK:
            # Never replay an accepted POST, even if the stream breaks before its first token.
            if not self.started:
                self.error(503, "QALT worker unavailable")
            self.close_connection = True

    def forward(self, worker, body, session):
        conn = http.client.HTTPConnection(LOCAL, worker.port, timeout=600)
        headers = {"Content-Type": "application/json"}
        if session:
            # Keep the client label out of worker traffic.
            headers["X-QALT-Session"] = session.hex()
        if self.server.worker_auth:
            headers["Authorization"] = self.server.worker_auth
        if self.headers.get("X-QALT-Include-Reasoning") == "1":
            headers["X-QALT-Include-Reasoning"] = "1"
        try:
            conn.request("POST", self.path, body=body, headers=headers)
            response = conn.getresponse()
            self.started = True
            self.send_response(response.status)
            self.send_header(
                "Content-Type", response.getheader("Content-Type", "application/json")
            )
            self.send_header("X-QALT-GPU", str(worker.device))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.close_connection = True
            self.end_headers()
            while chunk := response.read1(65536):
                self.wfile.write(chunk)
            if response.status == 200:
                self.server.pool.remember(session, worker)
        finally:
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", nargs="+", type=int, required=True)
    parser.add_argument("--port", type=int, default=18090)
    args = parser.parse_args()
    if args.port in args.workers or not all(
        0 < p < 65536 for p in [args.port, *args.workers]
    ):
        parser.error("Use distinct, valid loopback ports")
    try:
        key = os.getenv("QALT_API_KEY", "")
        token(key)
        upstream = os.getenv("QALT_UPSTREAM_KEY", "")
        auth = token(upstream) if upstream else None
        pool = Pool([Worker.discover(port, auth) for port in args.workers])
        with Gateway(args.port, pool, key, upstream) as server:
            print(
                f"QALT pool · http://{LOCAL}:{args.port}/v1 · {pool.model}", flush=True
            )
            server.serve_forever()
    except BAD_BACKEND as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
