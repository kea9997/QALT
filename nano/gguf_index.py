"""Read GGUF v3 directories in memory. No model conversion or disk index."""

import math
import struct
from pathlib import Path

# GGML type -> (elements, bytes)
BLOCK = {
    0: (1, 4),
    1: (1, 2),
    8: (32, 34),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    16: (256, 66),
    17: (256, 74),
    18: (256, 98),
    20: (32, 18),
    21: (256, 110),
    22: (256, 82),
    23: (256, 136),
    29: (256, 56),
    30: (1, 2),
    39: (32, 17),
    42: (64, 18),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def directory(path):
    with Path(path).open("rb") as f:

        def read(size):
            data = f.read(size)
            check(len(data) == size, "truncated GGUF directory")
            return data

        def number(fmt):
            size = struct.calcsize("<" + fmt)
            return struct.unpack("<" + fmt, read(size))[0]

        def string():
            n = number("Q")
            check(n <= 16 << 20, "oversize string")
            return read(n).decode()

        def value(kind, depth=0):
            if kind == 8:
                return string()
            if kind == 9:
                sub, count = number("I"), number("Q")
                check(depth < 2 and count < 1_000_000, "oversize array")
                return [value(sub, depth + 1) for _ in range(count)]
            check(kind <= 12, f"unsupported metadata type {kind}")
            return number("BbHhIif?xxQqd"[kind])

        check(f.read(4) == b"GGUF" and number("I") == 3, "expected GGUF v3")
        n, m = number("Q"), number("Q")
        check(n < 100000 and m < 100000, "oversize directory")
        md = {string(): value(number("I")) for _ in range(m)}
        tensors = {}
        for _ in range(n):
            name, rank = string(), number("I")
            check(name not in tensors and 1 <= rank <= 4, "bad tensor descriptor")
            dims = tuple(number("Q") for _ in range(rank))
            kind, offset = number("I"), number("Q")
            # Preserve the fourth dimension in the layout signature. The
            # native loader consumes only the first three dimensions.
            check(rank < 4 or dims[-1] == 1, f"non-singleton fourth dimension in {name}")
            check(kind in BLOCK, f"unsupported GGML type {kind}")
            block, size = BLOCK[kind]
            check(min(dims) and not dims[0] % block, name)
            tensors[name] = dims, kind, offset, math.prod(dims) // block * size
        align = md.get("general.alignment", 32)
        check(align in (32, 64, 128, 256, 4096), "bad alignment")
        base = (f.tell() + align - 1) // align * align
        return md, tensors, base
