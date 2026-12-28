"""Stage official source kits away from live weights and private settings."""

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import urllib.request
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from . import __version__

API = "https://api.github.com/repos/kea9997/QALT/releases/latest"
ORIGIN = "https://github.com/kea9997/QALT/releases/download/"
BASE = Path(
    os.environ.get("QALT_INSTALL_ROOT", Path(__file__).resolve().parents[1])
).resolve()
STORE = BASE / ".qalt-releases"
LOCK = threading.Lock()
MAX = 64 * 1024 * 1024


def version(tag):
    if not isinstance(tag, str) or not re.fullmatch(
        r"v[0-9]{1,5}\.[0-9]{1,5}\.[0-9]{1,5}", tag
    ):
        raise ValueError("invalid tag")
    return tuple(map(int, tag[1:].split(".")))


def root(tag):
    if tag == "original":
        return BASE
    version(tag)
    dest = STORE / tag
    if dest.resolve() != dest or not (dest / "glimmer/launch.py").is_file():
        raise ValueError("missing installation")
    return dest


def state():
    f = STORE / "active.json"
    if not f.exists():
        return {"active": "original", "previous": None}
    data = json.loads(f.read_text(encoding="utf8"))
    for slot in ("active", "previous"):
        root(data[slot])
    return data


def choose(tag):
    old = state()["active"]
    root(tag)
    if old == tag:
        return
    STORE.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=STORE, delete=False) as f:
        json.dump({"active": tag, "previous": old}, f)
    os.replace(f.name, STORE / "active.json")


class GithubOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urlsplit(newurl)
        if parsed.scheme != "https" or parsed.netloc not in (
            "github.com",
            "release-assets.githubusercontent.com",
            "objects.githubusercontent.com",
        ):
            raise ValueError("Unexpected download host")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, limit):
    with urllib.request.build_opener(GithubOnly()).open(url, timeout=20) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise ValueError("oversized file")
    return data


def latest():
    item = json.loads(download(API, 2**20))
    tag = item["tag_name"]
    version(tag)
    if item["draft"] or item["prerelease"]:
        raise ValueError("not a stable release")
    name = f"QALT-{tag}.zip"
    asset = next((a for a in item["assets"] if a["name"] == name), None)
    if not asset or not re.fullmatch("sha256:[a-f0-9]{64}", asset.get("digest") or ""):
        raise ValueError("missing asset digest")
    return tag, name, asset["digest"][7:]


def stage(tag, blob, digest):
    version(tag)
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError("invalid checksum")
    STORE.mkdir(exist_ok=True)
    target = STORE / tag
    if STORE.resolve() != STORE or target.exists():
        raise FileExistsError(tag)
    if not zipfile.is_zipfile(io.BytesIO(blob)):
        raise ValueError("invalid archive")
    with (
        tempfile.TemporaryDirectory(dir=STORE) as temp,
        zipfile.ZipFile(io.BytesIO(blob)) as arc,
    ):
        files = arc.infolist()
        if len(files) > 10000 or sum(f.file_size for f in files) > MAX * 4:
            raise ValueError("extraction limit")
        prefix = f"QALT-{tag}/"
        for f in files:
            name = f.filename
            if (
                not name.startswith(prefix)
                or "\\" in name
                or ":" in name
                or (f.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError("invalid entry")
            rel = name[len(prefix) :].rstrip("/")
            if not rel and f.is_dir():
                continue
            if any(
                part in ("", ".", "..") or part.endswith((" ", "."))
                for part in rel.split("/")
            ):
                raise ValueError("invalid path")
            if f.is_dir():
                continue
            if any(
                re.fullmatch(
                    r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])",
                    part.split(".")[0].strip(),
                )
                for part in rel.split("/")
            ):
                raise ValueError("reserved path")
            dest = Path(temp) / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as fh:
                fh.write(arc.read(f))
        folder = Path(temp)
        if (
            not (folder / "glimmer/launch.py").is_file()
            or not (folder / "src/chat.html").is_file()
        ):
            raise ValueError("incomplete kit")
        if not re.fullmatch(
            r'__version__\s*=\s*["\']' + re.escape(tag[1:]) + r'["\']',
            (folder / "glimmer/__init__.py").read_text(encoding="utf8").strip(),
        ):
            raise ValueError("version mismatch")
        for src in (folder / "glimmer").glob("*.py"):
            compile(src.read_bytes(), str(src), "exec")
        folder.rename(target)


def manage(action, requested=None):
    if action not in ("status", "check", "install", "rollback"):
        raise ValueError("unsupported action")
    with LOCK:
        result = {
            "version": __version__,
            "managed": os.environ.get("QALT_MANAGED") == "1"
            and sys.platform == "win32",
        }
        if action in ("check", "install"):
            tag, name, digest = latest()
            current, marker, _ = __version__.partition(".dev")
            ahead = version(tag) > version("v" + current)
            result.update(
                latest=tag, upgrade=ahead or (bool(marker) and tag == "v" + current)
            )
        if action in ("install", "rollback"):
            if not result["managed"]:
                raise ValueError("managed launcher required")
            if action == "install":
                if requested != tag or not result["upgrade"]:
                    raise ValueError("version changed")
                stage(tag, download(ORIGIN + tag + "/" + name, MAX), digest)
                choose(tag)
            else:
                prior = state()["previous"]
                if not prior or prior != requested:
                    raise ValueError("rollback unavailable")
                choose(prior)
        return dict(result, **state())


def launch():
    with LOCK:
        folder = root(state()["active"])
    STORE.mkdir(exist_ok=True)
    env = dict(
        os.environ, QALT_MANAGED="1", QALT_INSTALL_ROOT=str(BASE), QALT_USAGE_TRAY="1"
    )
    cmd = [sys.executable, "-X", "utf8", "-m", "glimmer.launch", *sys.argv[1:]]
    return subprocess.call(cmd, cwd=folder, env=env)


if __name__ == "__main__":
    if sys.argv[1:] == ["--rollback"]:
        previous = state()["previous"]
        if not previous:
            raise SystemExit("No previous installation")
        choose(previous)
    else:
        raise SystemExit(launch())
