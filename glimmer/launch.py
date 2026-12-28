"""Start QALT on tested 24 GB GPU profiles without changing system settings."""

import argparse
import csv
import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import time
import webbrowser
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from . import __version__
from .download_nvfp4 import REPOS, ROOT
from .pool import BAD_BACKEND, LOCAL, Gateway, Pool, Worker, token

HOME = Path(__file__).resolve().parents[1]
VERSION = __version__


@dataclass(frozen=True)
class GPU:
    index: int
    name: str
    cap: str
    total: int
    free: int
    driver: str

    def backend(self, platform):
        if self.total < 23000:
            return None
        if platform == "win32" and self.index == 0 and self.cap == "12.0":
            return "nvfp4"
        if platform == "linux" and self.cap == "8.6" and "3090" in self.name:
            return "int4"
        return None


def worker_options(backend, free_mib):
    """Leave extra margin on busy cards. The allocator checks again after loading."""
    if backend == "int4":
        return ["--no-pair-decode", "--max-batch-size", "1"]
    slots = 4 if free_mib >= 22528 else 2
    return ["--pair-decode", "--max-batch-size", str(slots)]


def inventory():
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,compute_cap,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=8,
    )
    return [
        GPU(int(i), name, cap, int(total), int(free), driver)
        for i, name, cap, total, free, driver in csv.reader(
            raw.splitlines(), skipinitialspace=True
        )
    ]


def select(cards, platform, index=None):
    supported = [
        g for g in cards if g.backend(platform) and (index is None or g.index == index)
    ]
    if not supported:
        raise ValueError(
            "Expected Windows SM120 GPU 0 or Linux RTX 3090, each with 24 GB VRAM"
        )
    return supported


def weights(backend, model=None, assistant=None):
    if backend == "nvfp4":
        default, draft = [ROOT / r.split("/")[1] for r in REPOS]
    else:
        base = Path.home() / ".local/share/muse-glimmer-15/models"
        if not (base / "INT4").is_dir():
            base = ROOT
        default, draft = base / "INT4", base / "INT4-assistant"
    target = Path(model or default).expanduser().resolve()
    if assistant == "ko":
        draft = draft.with_name(draft.name + "-KO-DFlash2")
    elif assistant and assistant != "stock":
        draft = Path(assistant)
    return target, draft.expanduser().resolve()


def missing(path):
    if not (path / "config.json").is_file():
        return True
    index = path / "model.safetensors.index.json"
    if index.is_file():
        parts = set(
            json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
        )
        return not parts or any(
            Path(name).name != name or not (path / name).is_file() for name in parts
        )
    return not (path / "model.safetensors").is_file()


def preflight(ports):
    if any(not 1 <= p <= 65535 for p in ports) or len(set(ports)) != len(ports):
        raise ValueError("API, dashboard and worker ports must be distinct (1–65535)")
    with ExitStack() as stack:
        for port in ports:
            sock = stack.enter_context(socket.socket())
            # Match TCPServer on Unix so TIME_WAIT does not block a quick restart.
            if sys.platform != "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((LOCAL, port))
                sock.listen(1)
            except OSError as exc:
                raise ValueError(
                    f"Port {port} is occupied. Close the old server or choose another port."
                ) from exc


def stop(child):
    if child.stdin:
        child.stdin.close()
    try:
        child.wait(timeout=6)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:
            child.wait(timeout=4)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def serve(args, cards, backend, model, assistant, key):
    dual = len(cards) > 1
    worker_key = secrets.token_urlsafe(32) if dual else key
    boards = [args.dashboard + i for i in range(len(cards))]
    ports = [args.port + 1 + i for i in range(len(cards))] if dual else [args.port]
    preflight(boards + ports + ([args.port] if dual else []))
    children = []
    with ExitStack() as stack:
        for gpu, port, board in zip(cards, ports, boards):
            command = [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "glimmer.local_api",
                "--backend",
                backend,
                "--device",
                str(gpu.index),
                "--port",
                str(port),
                "--dashboard-port",
                str(board),
                "--model",
                str(model),
                "--assistant",
                str(assistant),
                "--ctx",
                str(args.ctx),
                "--smart-unload",
                "--exit-on-stdin-close",
            ]
            command.extend(worker_options(backend, gpu.free))
            if os.environ.get("QALT_MANAGED") == "1":
                data = Path(os.environ["QALT_INSTALL_ROOT"]) / ".qalt-releases"
                command.extend(
                    ["--dashboard-history", str(data / f"gpu-{gpu.index}-speed.json")]
                )
            child = subprocess.Popen(
                command,
                cwd=HOME,
                stdin=subprocess.PIPE,
                env={
                    **os.environ,
                    "QALT_API_KEY": worker_key,
                    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                },
            )
            stack.callback(stop, child)
            children.append(child)
        workers = []
        deadline = time.monotonic() + 120
        for gpu, child, port, board in zip(cards, children, ports, boards):
            while True:
                if child.poll() is not None:
                    raise RuntimeError(f"GPU {gpu.index} exited during startup")
                try:
                    # The native listener binds before loading its tokenizer.
                    worker = Worker.discover(port, token(worker_key), timeout=15)
                except BAD_BACKEND:
                    if time.monotonic() > deadline:
                        raise RuntimeError("Worker readiness timed out")
                    time.sleep(0.25)
                    continue
                if (
                    worker.device != gpu.index
                    or worker.model != "muse-glimmer-1.5-30b-" + backend
                ):
                    raise ValueError("Unexpected worker identity")
                workers.append(worker)
                print(f"GPU {gpu.index} dashboard: http://{LOCAL}:{board}/", flush=True)
                break
        if dual:
            import threading

            server = stack.enter_context(
                Gateway(args.port, Pool(workers), key, worker_key)
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            stack.callback(server.shutdown)
        print(
            f"API: http://{LOCAL}:{args.port}/v1   Model: {workers[0].model}",
            flush=True,
        )
        print("Keep this window open. Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            webbrowser.open(f"http://{LOCAL}:{boards[0]}/")
        reported = set()
        while True:
            for gpu, child in zip(cards, children):
                if child.poll() is not None and gpu.index not in reported:
                    print(f"GPU {gpu.index} stopped.", flush=True)
                    reported.add(gpu.index)
            if len(reported) == len(children):
                raise RuntimeError("No workers running")
            time.sleep(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Inspect hardware and model files only"
    )
    mode.add_argument(
        "--download",
        action="store_true",
        help="Download or verify the pinned Windows pair",
    )
    p.add_argument("--device", type=int, help="Use only this NVIDIA index")
    p.add_argument("--model", default=os.getenv("MODEL"))
    p.add_argument(
        "--assistant", default=os.getenv("ASSISTANT") or os.getenv("QALT_ASSISTANT")
    )
    p.add_argument("--port", type=int, default=18090)
    p.add_argument("--dashboard", type=int, default=8089)
    p.add_argument("--ctx", type=int, default=262144)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--first-run", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    try:
        if not 1 <= args.ctx <= 262144:
            p.error("--ctx must be in 1..262144")
        if "CUDA_VISIBLE_DEVICES" in os.environ:
            p.error(
                "Device remapping is active. Use glimmer.local_api with explicit ordinals."
            )
        print("QALT", VERSION, flush=True)
        devices = inventory()
        for g in devices:
            print(
                f"[{g.index}] {g.name} | {g.free}/{g.total} MiB free | driver {g.driver}"
            )
        cards = select(devices, sys.platform, args.device)
        backend = cards[0].backend(sys.platform)
        for card in cards:
            print(
                f"GPU {card.index} · {backend} · up to {worker_options(backend, card.free)[-1]} active requests"
            )
        model, assistant = weights(backend, args.model, args.assistant)
        absent = missing(model) or missing(assistant)
        print(f"{backend.upper()} · {len(cards)} worker(s) · context {args.ctx:,}")
        print(
            "Model pair:",
            "missing or incomplete"
            if absent
            else "present (size and hashes not checked)",
        )
        if args.check:
            return
        if args.download or (absent and args.first_run and backend == "nvfp4"):
            if (
                backend != "nvfp4"
                or args.model
                or args.assistant not in (None, "", "stock")
            ):
                p.error(
                    "Automatic downloads support only the default Windows NVFP4 pair"
                )
            if absent and shutil.disk_usage(HOME).free < max(
                0,
                25_000_000_000
                - sum(
                    f.stat().st_size
                    for path in (model, assistant)
                    for f in path.glob("*.safetensors*")
                    if f.is_file()
                ),
            ):
                p.error("Allow 25 GB of disk space for a fresh install")
            print("Review the model terms. A fresh download uses about 19.3 GB.")
            for repo in REPOS:
                print("https://huggingface.co/" + repo)
            if input("Download or verify this pair? [y/N] ").strip().lower() not in (
                "y",
                "yes",
            ):
                p.error("Download cancelled")
            from .download_nvfp4 import main as download

            download()
            if args.download:
                return
            absent = missing(model) or missing(assistant)
        if absent:
            p.error(
                "Incomplete weights. Set MODEL and ASSISTANT directories or run --download on Windows."
            )
        if backend == "int4" and not (HOME / "glimmer/kernels.so").is_file():
            p.error("Build the CUDA kernels with bash glimmer/build.sh")
        available = [g for g in cards if g.free >= 21504]
        if not available:
            p.error(
                "Need at least 21 GiB free per worker. Close other inference apps first."
            )
        if len(available) < len(cards):
            print("Skipping GPUs with less than 21 GiB free")
        key = os.environ.get("QALT_API_KEY")
        if not key:
            key = secrets.token_urlsafe(32)
            print("Dashboard mode. For API clients, set QALT_API_KEY before starting.")
        token(key)
        serve(args, available, backend, model, assistant, key)
    except KeyboardInterrupt:
        print("Stopped.")
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        subprocess.SubprocessError,
    ) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
