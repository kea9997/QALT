"""Volatile engine-local KV snapshots for interrupted and edited conversations."""

import ctypes as C
import hashlib
import os
import secrets
import sys
from collections import deque
from dataclasses import dataclass

import numpy as np

MIN_TOKENS = 16384
SESSION_MIN_TOKENS = 2048
MAX_BYTES = 1280 << 20
DEFAULT_BUDGET_MIB = 4096
_SESSION_SECRET = secrets.token_bytes(32)


def session_digest(session):
    """Process-local cache namespace. The caller owns label normalization."""
    if not isinstance(session, str):
        raise TypeError("Expected a session string")
    if not session:
        return b""
    return hashlib.blake2b(
        session.encode("utf-8"), key=_SESSION_SECRET, digest_size=32
    ).digest()


def prefix_backed(engine):
    """An idle lane may have returned its physical pages to the driver."""
    count = len(engine.previous)
    if count > getattr(engine, "ctx", count):
        return False
    pages = getattr(engine, "paged_kv", None)
    rings = getattr(engine, "rings", None)
    return (pages is None or pages.capacity >= count) and (
        rings is None or rings.mapped_bytes > 0
    )


def frontier(previous, prompt, chunk):
    # Learn an aligned branch point only after actual repetition. The next
    # replay must still rebuild a complete DFlash tail from target activations.
    cap = min(len(previous), len(prompt) - 2049)
    if cap < 4096:
        return 0
    match = 0
    for a, b in zip(previous, prompt):
        if a != b or match == cap:
            break
        match += 1
    match -= match % chunk
    return match if match >= 4096 else 0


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


def regions(engine, count, *, draft_floor=None):
    for layer in engine.layers:
        if layer.local:
            rows = layer.cap if draft_floor is None else min(count, layer.cap)
            yield layer.kv, rows * 1024
        else:
            # Global packed data and scale planes have different strides.
            yield layer.kv, count * 256
            yield C.c_void_p(layer.kv.value + layer.cap * 256), count * 32
    if engine.draft is not None:
        for layer in engine.draft.layers:
            if draft_floor is None or count - draft_floor >= layer.cap:
                yield layer.cache, layer.cap * 4096
                continue
            # DFlash only commits a trailing window. Do not archive unused
            # rows of a reassigned lane under a different session's key.
            start = draft_floor % layer.cap
            rows = count - draft_floor
            first = min(rows, layer.cap - start)
            if first > 0:
                yield C.c_void_p(layer.cache.value + start * 4096), first * 4096
            if rows > first:
                yield layer.cache, (rows - first) * 4096


def layout_signature(engine):
    draft = getattr(engine, "draft", None)
    draft_caps = (
        tuple(int(layer.cap) for layer in draft.layers) if draft is not None else ()
    )
    return (
        len(engine.layers),
        tuple((bool(layer.local), int(layer.cap)) for layer in engine.layers),
        draft_caps,
    )


def _block_size_matches(block, expected):
    if hasattr(block, "nbytes"):
        return int(block.nbytes) == expected
    if isinstance(block, (bytes, bytearray, memoryview)):
        return len(block) == expected
    return True


@dataclass
class Snapshot:
    tokens: tuple
    written: int
    floor: int
    layout: tuple
    blocks: list
    size: int
    from_sleep: bool = False
    session_key: bytes = b""
    compact_rings: bool = False


class HostPrefix:
    """Multi-slot LRU host RAM KV prefix cache. No GPU addresses escape their owning engine."""

    def __init__(self, budget_bytes=None):
        if budget_bytes is None:
            raw = os.environ.get("QALT_HOST_PREFIX_MIB")
            mib = DEFAULT_BUDGET_MIB
            if raw:
                try:
                    mib = max(0, int(raw.strip()))
                except ValueError:
                    pass
            budget_bytes = mib << 20
        self.budget_bytes = max(0, int(budget_bytes))
        self.slots = deque()
        self.used_bytes = 0

    @property
    def saved(self):
        return self.slots[-1] if self.slots else None

    @saved.setter
    def saved(self, value):
        self.slots.clear()
        self.used_bytes = 0
        if value is not None:
            self.slots.append(value)
            self.used_bytes = value.size

    def _drop_mismatched(self, engine):
        sig = layout_signature(engine)
        kept = deque()
        used = 0
        for slot in self.slots:
            if slot.layout == sig:
                kept.append(slot)
                used += slot.size
        self.slots = kept
        self.used_bytes = used

    def _archive_live(self, engine, *, min_tokens=None, from_sleep=False):
        count = len(engine.previous)
        key = getattr(engine, "_session_key", b"")
        if min_tokens is None:
            min_tokens = SESSION_MIN_TOKENS if key else MIN_TOKENS
        if (
            self.budget_bytes == 0
            or count < min_tokens
            or engine.previous_draft is not engine.draft
            or not prefix_backed(engine)
        ):
            return 0
        sig = layout_signature(engine)
        # Avoid re-archiving an exact duplicate already in RAM.
        for idx, slot in enumerate(self.slots):
            if (
                slot.session_key == key
                and slot.layout == sig
                and slot.tokens == engine.previous
                and slot.written == engine.written
                and slot.floor == engine.draft_floor
            ):
                slot.from_sleep = slot.from_sleep or from_sleep
                del self.slots[idx]
                self.slots.append(slot)
                return 0
        compact = getattr(engine, "_session_rings", False)
        spans = list(
            regions(engine, count, draft_floor=engine.draft_floor if compact else None)
        )
        size = sum(n for _, n in spans)
        if size > self.budget_bytes or not enough_memory(size):
            return 0
        while self.slots and self.used_bytes + size > self.budget_bytes:
            old = self.slots.popleft()
            self.used_bytes = max(0, self.used_bytes - old.size)
        if self.used_bytes + size > self.budget_bytes:
            return 0
        try:
            blocks = [engine.g.get(p, n, np.uint8) for p, n in spans]
        except MemoryError:
            return 0
        snap = Snapshot(
            engine.previous,
            engine.written,
            engine.draft_floor,
            sig,
            blocks,
            size,
            from_sleep=from_sleep,
            session_key=key,
            compact_rings=compact,
        )
        self.slots.append(snap)
        self.used_bytes += size
        return size

    def archive_for_sleep(self, engine, min_tokens=1024):
        """Persist the live KV prefix into RAM before closing an engine for sleep."""
        if getattr(engine, "_session_key", b""):
            min_tokens = max(SESSION_MIN_TOKENS, min_tokens)
        return self._archive_live(engine, min_tokens=min_tokens, from_sleep=True)

    def archive_for_switch(self, engine):
        """Retain the outgoing prefix within the same bounded host LRU."""
        return self._archive_live(engine)

    def swap(self, engine, prompt, cached):
        rings = getattr(engine, "rings", None)
        if rings is not None and not rings.mapped_bytes:
            return 0, None, 0
        # Check before ensure() can remap a lost part of the outgoing prefix.
        archive = not cached and bool(engine.previous) and prefix_backed(engine)
        self._drop_mismatched(engine)
        key = getattr(engine, "_session_key", b"")
        minimum = SESSION_MIN_TOKENS if key else MIN_TOKENS
        min_hit = max(minimum, cached + 4096) if cached else minimum
        cap = engine.layers[0].cap
        best_idx = None
        best_hit = 0
        for idx, slot in enumerate(self.slots):
            if slot.session_key != key or len(slot.tokens) > getattr(
                engine, "ctx", len(slot.tokens)
            ):
                continue
            slot_min = 1024 if (slot.from_sleep and not key and not cached) else min_hit
            if min(len(prompt) - 1, len(slot.tokens)) < slot_min:
                continue
            hit = reusable(slot.tokens, prompt, slot.written, cap, slot.floor)
            # Break ties in favor of the most recently used (higher index) slot.
            if hit >= slot_min and hit >= best_hit:
                best_hit = hit
                best_idx = idx
        if best_idx is not None:
            chosen = self.slots[best_idx]
            spans = list(
                regions(
                    engine,
                    len(chosen.tokens),
                    draft_floor=chosen.floor if chosen.compact_rings else None,
                )
            )
            valid = len(spans) == len(chosen.blocks) and all(
                _block_size_matches(block, span_len)
                for (_, span_len), block in zip(spans, chosen.blocks)
            )
            arena = getattr(engine, "paged_kv", None)
            if valid and arena is not None:
                # A snapshot can exceed the requested prompt. If its complete
                # planes do not fit, keep both prefixes and use the live one.
                try:
                    arena.ensure(len(chosen.tokens))
                except MemoryError:
                    return cached, None, 0
            del self.slots[best_idx]
            self.used_bytes = max(0, self.used_bytes - chosen.size)
            if not valid:
                return cached, None, 0
            # Archive the displaced live GPU prefix if eligible before overwriting GPU KV.
            if archive:
                self._archive_live(engine)
            # Invalidate the live prefix before the first destructive GPU write.
            if getattr(engine, "edit_cache", None) is not None:
                engine.edit_cache.windows.clear()
            engine._clear_active()
            for (ptr, _), block in zip(spans, chosen.blocks):
                engine.g.put(block, ptr)
            engine.g.sync()
            engine.draft_floor = chosen.floor
            return best_hit, "restore", chosen.size
        if cached:
            return cached, None, 0
        size = self._archive_live(engine)
        if size:
            return cached, "save", size
        return cached, None, 0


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
