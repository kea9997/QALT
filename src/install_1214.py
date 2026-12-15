"""Install or verify the pinned QALT 1214 acceleration assets (Python 3.11+)."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://github.com/kea9997/QALT/releases/download/assets-1214-v1.0.0/"
       "QALT-DeepSeek-1214-Acceleration-v1.0.zip")
ZIP_SIZE = 139871052
ZIP_SHA256 = "1b2be3e0f1493e89165b35713384237045a23dd226d6c4da64cd96800ee5bdaf"
FILES = {
    "eagle/eagle_1214.bin": (176697344,
        "44c9e70ae0a6dcbb84fdd4526589748768ee7d24168e8c0222688ed5ce3cd927"),
    "eagle/shortlist_1214.i32": (131072,
        "30ec5ece3ceeb989ddbd83d310d7cda1ca38311a877e4b5c9873665137ee408c"),
    "eagle/training_1214.json": (789,
        "1bb8bb27ca7521238fdf9880b526b12818e33924240398893ad68e7b5c2a0af6"),
    "models/hot_experts_general.bin": (30756,
        "1def0b01267920b2f890f281d287e95e4bc7ef80b210e7ea372f3ece2269a2df"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, size, expected):
    if not path.is_file() or path.stat().st_size != size or digest(path) != expected:
        raise ValueError(f"Size or SHA256 mismatch for {path}. No existing files replaced.")


def download(path):
    print(f"Downloading {URL}", flush=True)
    with urllib.request.urlopen(URL, timeout=90) as response, path.open("xb") as dest:
        remaining = ZIP_SIZE
        while chunk := response.read(1024 * 1024):
            remaining -= len(chunk)
            if remaining < 0:
                raise ValueError("Download exceeds the release size")
            dest.write(chunk)


def install(root, archive=None, verify=False):
    missing = []
    for name, spec in FILES.items():
        path = root / name
        if path.is_symlink() or path.parent.resolve() != path.parent:
            raise ValueError(f"Refusing redirected path: {path}")
        if path.exists():
            check(path, *spec)
        else:
            missing.append(name)
    if verify and missing:
        raise ValueError("Missing files: " + ", ".join(missing))
    if missing:
        with tempfile.TemporaryDirectory(dir=root, prefix=".qalt-1214-") as work:
            stage = Path(work)
            if archive is None:
                archive = stage / "download.zip"
                download(archive)
            check(archive, ZIP_SIZE, ZIP_SHA256)
            # Never unpack arbitrary archive paths or publish unverified bytes.
            with zipfile.ZipFile(archive) as bundle:
                for name in missing:
                    temp = stage / Path(name).name
                    with bundle.open(name) as src, temp.open("xb") as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                    check(temp, *FILES[name])
            # Publish the checkpoint last. Hard links fail if a target appeared.
            for name in reversed(missing):
                target = root / name
                target.parent.mkdir(exist_ok=True)
                os.link(stage / target.name, target)
                print(f"Installed {name}")
        for name in missing:
            check(root / name, *FILES[name])
    print("Verified all four QALT 1214 assets (SHA256).")
    print("GGUF weights and model configuration are separate. See README.md.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--verify", action="store_true", help="Only check installed files offline")
    group.add_argument("--archive", type=Path, help="Install from a local release ZIP")
    args = parser.parse_args()
    if sys.version_info < (3, 11):
        parser.error("Use Python 3.11 or later.")
    try:
        install(ROOT, args.archive, args.verify)
    except (OSError, ValueError, zipfile.BadZipFile, KeyError) as exc:
        parser.exit(1, f"1214 assets: {exc}\n")


if __name__ == "__main__":
    main()
