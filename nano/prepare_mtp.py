"""Reproduce the benchmark Nano MTP GGUF from two specific local files (no GPU)."""

import argparse
import hashlib
import os
import struct
import tempfile
from pathlib import Path

if __package__:
    from .gguf_index import directory
else:
    from gguf_index import directory

TARGET = "NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf"
DRAFT = "mtp-NemoChonk-Nano-95B-A7B-Preview.gguf"
TARGET_SHA = "2d9689e414ba2432a4ad4d19a48f0599faa0e9b75b02c0ffb6ec72afac5c1c3c"
DRAFT_SHA = "c087a2bec388b02386e72214138e7b56f067ba03770375d39b94946c704db4c3"
RESULT_SHA = "ef632084830035f28f2549cc998793f54fe0507e84c4acdb3f9cff484b8974f8"


def verify(path, expected):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(
            f"Unexpected SHA-256 for {path}. Check the pinned revision in nano/README.md."
        )
    print(f"Verified {path.name}  {digest}", flush=True)


def descriptor(name, shape, kind, offset):
    key = name.encode()
    return struct.pack(
        f"<Q{len(key)}sI{len(shape)}QIQ",
        len(key),
        key,
        len(shape),
        *shape,
        kind,
        offset,
    )


def prepare(target, draft, output):
    if output.exists():
        verify(output, RESULT_SHA)
        return
    verify(draft, DRAFT_SHA)
    verify(target, TARGET_SHA)
    _, base, base_start = directory(target)
    _, head, head_start = directory(draft)
    with target.open("rb") as main, draft.open("rb") as src:
        header = src.read(head_start)
        parts = []
        offset = 0
        for name, (shape, kind, pos, size) in sorted(
            head.items(), key=lambda item: item[1][2]
        ):
            old = descriptor(name, shape, kind, pos)
            if header.count(old) != 1:
                raise ValueError(f"Unexpected descriptor for {name}")
            stream, start = src, head_start
            # Match the target's Q8_0 embedding and output tensors exactly.
            if name in ("output.weight", "token_embd.weight"):
                dims, kind, pos, size = base[name]
                if dims[:2] != shape or kind != 8:
                    raise ValueError(f"Incompatible target tensor {name}")
                stream, start = main, base_start
            header = header.replace(old, descriptor(name, shape, kind, offset))
            parts.append((stream, start + pos, size))
            offset += size
        # Publish the verified result without replacing an existing path.
        with tempfile.NamedTemporaryFile(dir=output.parent) as tmp:
            tmp.write(header)
            for stream, pos, left in parts:
                stream.seek(pos)
                while left:
                    chunk = stream.read(min(left, 16 << 20))
                    if not chunk:
                        raise ValueError("Truncated tensor data")
                    tmp.write(chunk)
                    left -= len(chunk)
            tmp.flush()
            verify(Path(tmp.name), RESULT_SHA)
            os.link(tmp.name, output)
    print(f"Ready: {output}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", type=Path, default=Path("models") / TARGET)
    ap.add_argument("--draft", type=Path, default=Path("models") / DRAFT)
    ap.add_argument("--output", type=Path, default=Path("models/mtp.gguf"))
    args = ap.parse_args()
    try:
        prepare(args.target, args.draft, args.output)
    except (OSError, ValueError) as exc:
        ap.exit(1, f"{exc}\n")
