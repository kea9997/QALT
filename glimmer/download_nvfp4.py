"""Fetch only pinned Muse weights, tokenizer, metadata and license files."""

import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = (
    Path(os.getenv("QALT_INSTALL_ROOT", Path(__file__).resolve().parents[1])) / "models"
)
REPOS = {
    "Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored": "68330ef0ef16e86511b56b780a9f02885960f5d3",
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant": "29586efd3008f8df8f0c6fd573ec283e3cd85e43",
}
BASE = "https://huggingface.co/"


def verify(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"]:
        return False
    with path.open("rb") as f:
        if "lfs" in spec:
            return hashlib.file_digest(f, "sha256").hexdigest() == spec["lfs"]["sha256"]
        return (
            hashlib.sha1(f"blob {spec['size']}\0".encode() + f.read()).hexdigest()
            == spec["blobId"]
        )


def fetch(job):
    repo, rev, spec = job
    path = ROOT / repo.split("/")[1] / spec["rfilename"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if verify(path, spec):
            print("verified", path.name, flush=True)
            return
        raise ValueError(f"Existing file failed validation: {path}")
    part = path.with_suffix(path.suffix + ".part")
    for attempt in range(7):
        pos = part.stat().st_size if part.exists() else 0
        if pos == spec["size"]:
            break
        try:
            req = Request(
                f"{BASE}{repo}/resolve/{rev}/{path.name}",
                headers={"Range": f"bytes={pos}-"} if pos else {},
            )
            with urlopen(req, timeout=90) as r:
                if pos and not r.headers.get("Content-Range", "").startswith(
                    f"bytes {pos}-"
                ):
                    raise ValueError("Server did not honor resume")
                with part.open("ab") as f:
                    while data := r.read(2**20):
                        f.write(data)
            if part.stat().st_size == spec["size"]:
                break
        except OSError as e:
            print(path.name, type(e).__name__, getattr(e, "code", ""), flush=True)
            time.sleep(2**attempt)
    if not verify(part, spec):
        raise ValueError(f"Invalid or incomplete download: {part}")
    part.rename(path)
    print("verified", path.name, spec["size"], flush=True)


def main():
    jobs = []
    for repo, rev in REPOS.items():
        with urlopen(
            f"{BASE}api/models/{repo}/revision/{rev}?blobs=true", timeout=30
        ) as r:
            meta = json.load(r)
        if meta["sha"] != rev:
            raise ValueError("Revision mismatch")
        for item in meta["siblings"]:
            name = item["rfilename"]
            if Path(name).name != name or "/" in name or "\\" in name:
                continue
            if (
                name.endswith((".json", ".jinja", ".md"))
                or name == "LICENSE"
                or (name.startswith("model") and name.endswith(".safetensors"))
            ):
                jobs.append((repo, rev, item))
    with concurrent.futures.ThreadPoolExecutor(7) as pool:
        list(pool.map(fetch, sorted(jobs, key=lambda job: job[2]["size"])))
    print("Verified all", len(jobs), "files", flush=True)


if __name__ == "__main__":
    main()
