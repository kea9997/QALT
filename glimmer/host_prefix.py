"""Volatile engine-local KV snapshots for interrupted and edited conversations."""

import ctypes as C
import sys
from dataclasses import dataclass

import numpy as np

MIN_TOKENS = 16384
MAX_BYTES = 1280 << 20


def reusable(previous, prompt, written, cap, draft_floor):
    count = 0
    for a, b in zip(previous, prompt):
        if a != b:
            break
        count += 1
    count = min(count, len(prompt) - 1)
    # Rejected speculative writes can overwrite earlier ring positions.
    if max(written - cap, draft_floor) > max(0, count - 2047):
        return 0
    return count


def enough_memory(size):
    if size > MAX_BYTES:
        return False
    if sys.platform != "win32":
        return True
    # MEMORYSTATUSEX starts with two DWORDs, then total/available physical RAM.
    status = (C.c_uint64 * 8)()
    status[0] = C.sizeof(status)
    return bool(C.windll.kernel32.GlobalMemoryStatusEx(C.byref(status))) and (
        status[2] >= size + (4 << 30)
    )


def regions(engine, count):
    for layer in engine.layers:
        if layer.local:
            yield layer.kv, layer.cap * 1024
        else:
            # Global packed data and scale planes have different strides.
            yield layer.kv, count * 256
            yield C.c_void_p(layer.kv.value + layer.cap * 256), count * 32
    if engine.draft is not None:
        for layer in engine.draft.layers:
            yield layer.cache, layer.cap * 4096


@dataclass
class Snapshot:
    tokens: tuple
    written: int
    floor: int
    draft: object
    blocks: list
    size: int


class HostPrefix:
    """Bounded to one CPU copy. No GPU addresses escape their owning engine."""

    def __init__(self):
        self.saved = None

    def swap(self, engine, prompt, cached):
        old = self.saved
        if old is not None and old.draft is not engine.draft:
            self.saved = old = None
        if old is not None and min(len(prompt) - 1, len(old.tokens)) >= max(
            MIN_TOKENS, cached + 4096
        ):
            hit = reusable(
                old.tokens, prompt, old.written, engine.layers[0].cap, old.floor
            )
            if hit >= max(MIN_TOKENS, cached + 4096):
                # Invalidate the live prefix before the first destructive write.
                # The next prefill rebuilds the tail from the first differing ID.
                engine.clear_prefix()
                for ptr, block in old.blocks:
                    engine.g.put(block, ptr)
                engine.g.sync()
                engine.draft_floor = old.floor
                return hit, "restore", old.size
        count = len(engine.previous)
        if (
            cached
            or count < MIN_TOKENS
            or engine.previous_draft is not engine.draft
            or (old is not None and count <= len(old.tokens))
        ):
            return cached, None, 0
        spans = list(regions(engine, count))
        size = sum(n for _, n in spans)
        if not enough_memory(size):
            return cached, None, 0
        self.saved = old = None
        try:
            # Use ordinary host memory, freed immediately on restore or reset.
            blocks = [(p, engine.g.get(p, n, np.uint8)) for p, n in spans]
        except MemoryError:
            return cached, None, 0
        self.saved = Snapshot(
            engine.previous,
            engine.written,
            engine.draft_floor,
            engine.draft,
            blocks,
            size,
        )
        return cached, "save", size


class EditCheckpoints:
    """Share the live global KV prefix, retaining just three local windows."""

    def __init__(self):
        self.windows = {}

    def plan(self, start, length, chunk):
        # Anything after start is about to be overwritten on the device.
        self.windows = {n: v for n, v in self.windows.items() if n <= start}
        if length < MIN_TOKENS or length - start < 2048:
            return ()
        blocks = (length - start - 2048) // chunk
        # Aligned with actual prefill calls, no extra projection passes.
        return tuple(
            start + (blocks - d) * chunk
            for d in (0, 3, 15)
            if blocks > d and start + (blocks - d) * chunk >= 4096
        )

    def capture(self, engine, end):
        # Every replay rebuilds at least 2,048 tokens of DFlash trailing KV.
        # The target needs exactly 2,047 rows preceding its first new token.
        local = [layer for layer in engine.layers if layer.local]
        if not local or not enough_memory(len(local) * 2047 * 1024):
            return
        if len(self.windows) >= 3:
            del self.windows[min(self.windows)]
        blocks = []
        try:
            for layer in local:
                slot = (end - 2047) % layer.cap
                count = min(2047, layer.cap - slot)
                ptr = C.c_void_p(layer.kv.value + slot * 1024)
                blocks.append((ptr, engine.g.get(ptr, count * 1024, np.uint8)))
                if count < 2047:
                    blocks.append(
                        (
                            layer.kv,
                            engine.g.get(layer.kv, (2047 - count) * 1024, np.uint8),
                        )
                    )
        except MemoryError:
            return
        self.windows[end] = blocks

    def restore(self, engine, prompt):
        if not self.windows or engine.previous_draft is not engine.draft:
            return 0, 0
        candidates = [
            n
            for n in self.windows
            if n + 2048 <= len(prompt) and n <= len(engine.previous)
        ]
        if not candidates:
            return 0, 0
        match = 0
        for a, b in zip(engine.previous, prompt):
            if a != b:
                break
            match += 1
        n = max((k for k in candidates if k <= match), default=0)
        if not n:
            return 0, 0
        engine._clear_active()
        size = 0
        for ptr, block in self.windows[n]:
            engine.g.put(block, ptr)
            size += block.nbytes
        engine.g.sync()
        engine.draft_floor = n
        return n, size
