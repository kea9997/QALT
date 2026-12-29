"""Single-GPU benchmark lifecycle. Only the local API owner may run models."""

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import threading
import time
import traceback
from datetime import UTC, date, datetime
from pathlib import Path

from . import __version__, quality500, quality_report
from .quality_cases import SIZES
from .quality_score import grade

ROOT = Path(os.getenv("QALT_INSTALL_ROOT", Path(__file__).resolve().parents[1]))
STORE = Path(os.getenv("QALT_BENCH_DIR", Path.home() / ".qalt" / "benchmarks"))
BASALT = "0.12.0"
EXE = ROOT / "downloads/basalt012/dist/basalt-v0.12.0-windows-x64/bin/basalt.exe"
EXE_DIGEST = "71fd53d5ac831b597d670aa6fe91fd0760f8335c639d7f27a5afc88a16fcd844"
PACK = ROOT / "downloads/basalt010/bzz.basalt"
ID = re.compile(r"[0-9a-f]{16}")
PHASES = {"complete", "cancelled", "failed", "interrupted"}
WEIGHTS = {"math": 0.4, "tool": 0.5, "json": 0.72, "dialog": 0.3, "code": 0.85}
LENGTH_COST = {4: 1.1, 8: 1.9, 16: 3.6, 32: 7.9, 64: 18.5, 128: 51.0}


class Cancelled(Exception):
    pass


def stamp():
    return datetime.now(UTC).isoformat(timespec="seconds")


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )
    temp.replace(path)


def read(path):
    if path.is_symlink() or path.stat().st_size > 16 << 20:
        raise ValueError("Invalid benchmark file")
    return json.loads(path.read_text("utf8"))


def cost(case):
    return LENGTH_COST[case.target // 1024] if case.target else WEIGHTS[case.group]


def overview(data):
    return {
        engine: {"version": data["versions"][engine], **scores["overall"]}
        for engine, scores in data["scores"].items()
    }


def import_run(directory, model, store=STORE):
    """Explicit local, regraded CLI import. The web API never accepts paths."""
    import shutil

    data = quality_report.report(directory, model)
    ident = secrets.token_hex(8)
    dest = store / ident
    dest.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(directory / "details.json", dest / "details.json")
    ending = max(p.stat().st_mtime for p in directory.glob("*.jsonl"))
    write(
        dest / "job.json",
        {
            "id": ident,
            "mode": data["config"]["mode"],
            "phase": "complete",
            "at": datetime.fromtimestamp(ending, UTC).isoformat(timespec="seconds"),
            "imported": True,
            "scores": overview(data),
            "model": data["config"]["model"],
            "assistant": data["config"]["assistant"],
            "version": data["config"]["version"],
        },
    )
    return ident


class Center:
    def __init__(self, board, store=None):
        self.board = board
        self.store = Path(store or STORE)
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.job = None
        self.owner = None
        self.samples = []
        self.started = 0
        self.history = {}
        try:
            self.load_history()
        except OSError:
            # History storage must not prevent the API from starting.
            pass

    def load_history(self):
        if not self.store.is_dir():
            return
        for folder in self.store.iterdir():
            if (
                not ID.fullmatch(folder.name)
                or folder.is_symlink()
                or not folder.is_dir()
            ):
                continue
            try:
                rec = read(folder / "job.json")
                if (
                    not isinstance(rec, dict)
                    or rec["id"] != folder.name
                    or rec["mode"] not in SIZES
                    or not isinstance(rec["at"], str)
                ):
                    continue
                if rec["phase"] not in PHASES:
                    rec["phase"] = "interrupted"
                self.history[folder.name] = rec
            except (ValueError, TypeError, KeyError, OSError):
                continue

    @property
    def running(self):
        return self.job is not None and self.job["phase"] not in PHASES

    @property
    def assistant(self):
        return (
            Path(self.board.runtime.model).parent
            / "Muse-Glimmer-1.5-30B-NVFP4-assistant"
        )

    def available(self):
        rt = self.board.runtime
        if getattr(rt, "backend", None) != "nvfp4" or sys.platform != "win32":
            return "backend"
        if not self.assistant.is_dir() or not (rt.model / "tokenizer.json").is_file():
            return "weights"
        return None

    def sample(self):
        gpu = self.board.telemetry.gpu or {}
        return {
            key: gpu.get(key)
            for key in (
                "name",
                "util_pct",
                "power_w",
                "power_limit_w",
                "temp_c",
                "vram_used_mib",
                "vram_total_mib",
            )
        }

    def status(self):
        with self.lock:
            job = dict(self.job) if self.job else None
            if self.running:
                job.update(
                    elapsed=round(time.monotonic() - self.started, 1),
                    cancelling=self.cancelled.is_set(),
                )
                job["samples"] = self.samples[-75:]
            last = max(self.history.values(), key=lambda v: v["at"], default={})
        return {
            "job": job,
            "last": last.get("id"),
            "gpu": self.sample(),
            "version": __version__,
            "reason": self.available(),
            "basalt": BASALT if EXE.is_file() and PACK.is_file() else None,
            "model": self.board.runtime.model.name
            if isinstance(self.board.runtime.model, Path)
            else "",
            "loaded": self.board.runtime.engine is not None,
        }

    def records(self):
        with self.lock:
            return sorted(self.history.values(), key=lambda v: v["at"], reverse=True)

    def detail(self, ident):
        if not ID.fullmatch(ident):
            raise ValueError("Bad id")
        with self.lock:
            record = self.history.get(ident)
            if not record or record["phase"] != "complete":
                raise ValueError("No result")
        directory = self.store / ident
        if directory.resolve().parent != self.store.resolve():
            raise ValueError("Bad directory")
        data = read(directory / "details.json")
        data["run"] = record
        if (directory / "samples.json").is_file():
            data["samples"] = read(directory / "samples.json")
        return data

    def start(self, mode):
        """Called from Dashboard.poll on the owner thread between requests."""
        server = self.owner
        if not isinstance(mode, str) or mode not in SIZES:
            return 400, {"error": "mode"}
        if server is None or (reason := self.available()):
            return 409, {"error": reason if server is not None else "backend"}
        if mode == "competitive" and not (EXE.is_file() and PACK.is_file()):
            return 409, {"error": "basalt"}
        rt = server.runtime
        with server.queue_lock, self.lock:
            if (
                server.closing
                or not server.pending.empty()
                or rt.active_since is not None
                or self.running
            ):
                return 409, {"error": "busy"}
            ident = secrets.token_hex(8)
            directory = self.store / ident
            job = {
                "id": ident,
                "mode": mode,
                "phase": "queued",
                "at": stamp(),
                "done": 0,
                "total": SIZES[mode] * (2 if mode == "competitive" else 1),
                "scores": {},
                "engine": "basalt" if mode == "competitive" else "qalt",
                "loaded_before": rt.engine is not None,
                "model": rt.model.name,
                "assistant": self.assistant.name,
                "version": quality500.VERSION,
            }
            try:
                directory.mkdir(parents=True, exist_ok=False)
                write(directory / "job.json", job)
            except OSError:
                return 500, {"error": "storage"}
            self.job = job
            self.started = time.monotonic()
            self.samples = []
            self.cancelled.clear()
            rt.benchmarking = True
        return 202, {"id": ident}

    def cancel(self, ident):
        with self.lock:
            if (
                not self.running
                or self.job["id"] != ident
                or self.job["phase"] == "restoring"
            ):
                return 409, {"error": "inactive"}
            self.cancelled.set()
            return 202, {"id": ident}

    def check(self):
        if self.cancelled.is_set() or self.owner.closing or self.board.stop.is_set():
            raise Cancelled

    def collect(self, stop):
        while not stop.is_set():
            row = self.sample()
            with self.lock:
                self.samples.append(
                    {
                        **row,
                        "s": round(time.monotonic() - self.started, 1),
                        "engine": self.job["engine"],
                    }
                )
            stop.wait(1)

    def progress(self, phase, engine, case=None, row=None):
        self.check()
        with self.lock:
            job = self.job
            if row is None:
                job.update(
                    phase=phase, engine=engine, current=case.key if case else None
                )
                return
            current = self.totals[engine]
            current["n"] += 1
            current["passed"] += int(grade(case, row) == "pass")
            current["native_stop"] += int(row["stop"])
            current["input"] += row["prompt"]
            current["generated"] += row["generated"]
            current["elapsed_s"] += row["end_s"]
            current["first"] += row["first_s"]
            current["cost"] += cost(case)
            seconds = current["elapsed_s"]
            first = current["first"]
            scores = {
                **job["scores"],
                engine: {
                    **current,
                    "version": BASALT if engine == "basalt" else __version__,
                    "decode_tok_s": round(
                        (current["generated"] - current["n"])
                        / max(seconds - first, 0.000001),
                        2,
                    ),
                    "prompt_tok_s": round(current["input"] / max(first, 0.000001), 2),
                },
            }
            done = job["done"] + 1
            work = sum(v["cost"] for v in self.totals.values())
            ratio = sum(v["elapsed_s"] for v in self.totals.values()) / max(0.01, work)
            job.update(
                done=done,
                scores=scores,
                eta=round(max(0, self.total_cost - work) * ratio, 1),
            )
            if done % 10 == 0:
                write(self.store / job["id"] / "job.json", job)

    def run(self):
        """Run exclusively on the CUDA owner. HTTP status and cancellation stay live."""
        if not self.running:
            return
        from .quality_cases import cases

        rt = self.owner.runtime
        job = self.job
        directory = self.store / job["id"]
        engines = ("basalt", "qalt") if job["mode"] == "competitive" else ("qalt",)
        stop = threading.Event()
        sampler = threading.Thread(target=self.collect, args=(stop,), daemon=True)
        callback = rt.on_unload
        history = list(rt.requests)
        old_reason = rt.last_unload_reason
        sparse = os.environ.get("QALT_SPARSE_GLOBAL")
        outcome = "failed"
        error = "benchmark"
        try:
            with self.lock:
                job["phase"] = "preparing"
            self.check()
            if "basalt" in engines:
                with EXE.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != EXE_DIGEST:
                        error = "binary"
                        raise ValueError("Unverified Basalt binary")
            self.total_cost = len(engines) * sum(cost(c) for c in cases(job["mode"]))
            self.totals = {
                e: dict.fromkeys(
                    (
                        "n",
                        "passed",
                        "native_stop",
                        "elapsed_s",
                        "first",
                        "input",
                        "generated",
                        "cost",
                    ),
                    0,
                )
                for e in engines
            }
            self.check()
            if job["loaded_before"]:
                rt.on_unload = None
                rt.unload(cold=False, reason="benchmark")
            self.board.sync()
            self.board.transition("benchmark")
            sampler.start()
            day = date.today()
            for engine in engines:
                self.progress("preparing", engine)
                args = argparse.Namespace(
                    mode=job["mode"],
                    date=day,
                    ctx=quality500.CONTEXT,
                    seed=1512,
                    model=rt.model,
                    assistant=self.assistant,
                    engine=engine,
                    exe=EXE,
                    pack=PACK,
                    basalt_version=BASALT,
                    directory=directory,
                )
                quality500.run(args, progress=self.progress)
            self.check()
            with self.lock:
                job.update(phase="scoring", current=None)
            summary = quality_report.report(directory, rt.model)
            self.check()
            with self.lock:
                job["scores"] = overview(summary)
            outcome, error = "complete", None
        except Cancelled:
            outcome, error = "cancelled", None
        except Exception:  # noqa: BLE001 - isolate benchmark failures from the inference server
            traceback.print_exc()
        finally:
            stop.set()
            if sampler.ident is not None:
                sampler.join(timeout=2)
            with self.lock:
                job.update(phase="restoring", current=None)
            if sparse is None:
                os.environ.pop("QALT_SPARSE_GLOBAL", None)
            else:
                os.environ["QALT_SPARSE_GLOBAL"] = sparse
            rt.on_unload = callback
            try:
                if (
                    job["loaded_before"]
                    and rt.engine is None
                    and not self.owner.closing
                ):
                    self.board.transition("loading")
                    rt.load()
                rt.last_unload_reason = old_reason
                rt.requests.clear()
                rt.requests.extend(history)
            except Exception:  # noqa: BLE001 - isolate benchmark failures from the inference server
                error = "restore"
                traceback.print_exc()
            finally:
                rt.last = time.monotonic()
                with self.lock:
                    job.update(
                        phase=outcome,
                        error=error,
                        elapsed=round(time.monotonic() - self.started, 1),
                        restored=(rt.engine is not None) == job["loaded_before"],
                    )
                    try:
                        write(directory / "samples.json", self.samples)
                        write(directory / "job.json", job)
                    except OSError:
                        job["error"] = "storage"
                    self.history[job["id"]] = dict(job)
                with self.owner.queue_lock:
                    rt.benchmarking = False
                self.board.sync()
