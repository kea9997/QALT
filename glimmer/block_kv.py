"""Opt-in Global NoPE 13-layer block KV cache and assembly planner for Muse Glimmer."""

import ctypes as C
import os
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from .host_prefix import enough_memory

DEFAULT_BLOCK_TOKENS = 4096
DEFAULT_BLOCK_KV_MIB = 4096
ANCHOR_LEN = 64
MASK64 = (1 << 64) - 1
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x00000100000001B3
ROLL_BASE = 0x9E3779B185EBCA87


@dataclass(frozen=True)
class BlockKvConfig:
    enabled: bool = False
    block_tokens: int = DEFAULT_BLOCK_TOKENS
    budget_bytes: int = DEFAULT_BLOCK_KV_MIB << 20
    anchor_len: int = ANCHOR_LEN

    @classmethod
    def from_env(cls, *, enabled=None):
        if enabled is None:
            raw = os.environ.get("QALT_BLOCK_KV", "").strip().lower()
            enabled = raw in ("1", "on", "true")
        raw_tokens = os.environ.get("QALT_BLOCK_KV_TOKENS")
        block_tokens = DEFAULT_BLOCK_TOKENS
        if raw_tokens:
            try:
                block_tokens = max(512, int(raw_tokens.strip()) // 64 * 64)
            except ValueError:
                pass
        raw_mib = os.environ.get("QALT_BLOCK_KV_MIB")
        budget_mib = DEFAULT_BLOCK_KV_MIB
        if raw_mib:
            try:
                budget_mib = max(0, int(raw_mib.strip()))
            except ValueError:
                pass
        return cls(
            enabled=bool(enabled),
            block_tokens=block_tokens,
            budget_bytes=budget_mib << 20,
            anchor_len=ANCHOR_LEN,
        )


@dataclass
class BlockKvEntry:
    token_hash: int
    anchor_hash: int
    tokens: tuple
    # Per global layer: (data_bytes_ndarray, scale_bytes_ndarray)
    global_layers: list
    total_bytes: int


@dataclass(frozen=True)
class CopySegment:
    dst_start: int
    length: int
    token_hash: int


@dataclass(frozen=True)
class ComputeSegment:
    start: int
    end: int


@dataclass
class BlockAssemblyPlan:
    segments: list
    copy_tokens: int = 0
    compute_tokens: int = 0


def token_hash(tokens):
    """FNV-1a 64-bit hash over token IDs."""
    h = FNV_OFFSET
    for t in tokens:
        v = int(t) & 0xFFFFFFFF
        for shift in (0, 8, 16, 24):
            h ^= (v >> shift) & 0xFF
            h = (h * FNV_PRIME) & MASK64
    return h


def _poly_hash(tokens):
    h = 0
    for t in tokens:
        h = (h * ROLL_BASE + (int(t) + 1)) & MASK64
    return h


class BlockKvStore:
    """Host RAM LRU store of Global NoPE KV blocks with O(N) rolling-hash matching."""

    def __init__(self, cfg=None):
        self.cfg = cfg or BlockKvConfig()
        self.entries = OrderedDict()
        self.anchor_index = {}
        self.used_bytes = 0

    @property
    def enabled(self):
        return self.cfg.enabled and self.cfg.budget_bytes > 0

    def clear(self):
        self.entries.clear()
        self.anchor_index.clear()
        self.used_bytes = 0

    def contains_hash(self, h):
        return h in self.entries

    def _evict_one(self):
        if not self.entries:
            return False
        th, entry = self.entries.popitem(last=False)
        self.used_bytes = max(0, self.used_bytes - entry.total_bytes)
        bucket = self.anchor_index.get(entry.anchor_hash)
        if bucket:
            if th in bucket:
                bucket.remove(th)
            if not bucket:
                del self.anchor_index[entry.anchor_hash]
        return True

    def insert_block(self, tokens, global_layers):
        """Store one Global NoPE KV block (all 13 global layers' data+scale planes)."""
        if (
            not self.enabled
            or len(tokens) < self.cfg.anchor_len
            or len(tokens) % 64 != 0
            or (len(tokens) != self.cfg.block_tokens and len(tokens) < 1024)
            or not global_layers
        ):
            return False
        tok_tuple = tuple(tokens)
        th = token_hash(tok_tuple)
        if th in self.entries:
            self.entries.move_to_end(th)
            return True
        kv_bytes = sum(d.nbytes + s.nbytes for d, s in global_layers)
        total_bytes = kv_bytes + len(tok_tuple) * 4
        if total_bytes <= 0 or total_bytes > self.cfg.budget_bytes:
            return False
        while self.used_bytes + total_bytes > self.cfg.budget_bytes:
            if not self._evict_one():
                break
        if self.used_bytes + total_bytes > self.cfg.budget_bytes:
            return False
        ah = _poly_hash(tok_tuple[: self.cfg.anchor_len])
        entry = BlockKvEntry(th, ah, tok_tuple, global_layers, total_bytes)
        self.entries[th] = entry
        self.anchor_index.setdefault(ah, []).append(th)
        self.used_bytes += total_bytes
        return True

    def plan_assembly(self, prefix_tokens):
        """Plan Copy and Compute segments for `prefix_tokens` (excluding the SWA tail)."""
        n = len(prefix_tokens)
        anchor = self.cfg.anchor_len
        plan = BlockAssemblyPlan([])
        if not self.enabled or n < anchor or not self.entries:
            if n:
                plan.segments.append(ComputeSegment(0, n))
                plan.compute_tokens = n
            return plan
        pow_base = pow(ROLL_BASE, anchor, 1 << 64)
        h = _poly_hash(prefix_tokens[:anchor])
        i = 0
        comp_start = None

        def flush(end):
            nonlocal comp_start
            if comp_start is not None and end > comp_start:
                plan.segments.append(ComputeSegment(comp_start, end))
                plan.compute_tokens += end - comp_start
            comp_start = None

        while i < n:
            matched = None
            if i + anchor <= n:
                candidates = self.anchor_index.get(h)
                if candidates:
                    best_len = 0
                    for th in candidates:
                        entry = self.entries.get(th)
                        if entry is None:
                            continue
                        elen = len(entry.tokens)
                        if (
                            i + elen <= n
                            and elen > best_len
                            and tuple(prefix_tokens[i : i + elen]) == entry.tokens
                        ):
                            best_len = elen
                            matched = (th, elen)
            if matched is not None:
                th, blen = matched
                flush(i)
                plan.segments.append(CopySegment(i, blen, th))
                plan.copy_tokens += blen
                self.entries.move_to_end(th)
                i += blen
                if i + anchor <= n:
                    h = _poly_hash(prefix_tokens[i : i + anchor])
                continue
            if comp_start is None:
                comp_start = i
            old = i
            i += 1
            if i + anchor <= n and old + anchor < n:
                out_tok = int(prefix_tokens[old]) + 1
                in_tok = int(prefix_tokens[old + anchor]) + 1
                h = (h * ROLL_BASE + in_tok - out_tok * pow_base) & MASK64
        flush(n)
        return plan

    def capture_from_engine(self, engine, tokens):
        """Capture non-overlapping Global NoPE blocks from live GPU KV into host RAM."""
        if not self.enabled:
            return 0
        block = self.cfg.block_tokens
        usable = len(tokens) - 2048
        if usable < block:
            return 0
        globals_ = [layer for layer in engine.layers if not layer.local]
        if not globals_:
            return 0
        per_block_bytes = len(globals_) * block * 288
        added = 0
        for start in range(0, usable - block + 1, block):
            chunk = tuple(tokens[start : start + block])
            th = token_hash(chunk)
            if th in self.entries:
                self.entries.move_to_end(th)
                continue
            if not enough_memory(per_block_bytes):
                break
            layers_data = []
            try:
                for layer in globals_:
                    data_ptr = C.c_void_p(layer.kv.value + start * 256)
                    scale_ptr = C.c_void_p(
                        layer.kv.value + layer.cap * 256 + start * 32
                    )
                    data = engine.g.get(data_ptr, block * 256, np.uint8)
                    scale = engine.g.get(scale_ptr, block * 32, np.uint8)
                    layers_data.append((data, scale))
            except MemoryError:
                break
            if self.insert_block(chunk, layers_data):
                added += 1
            else:
                break
        return added

    def copy_segment_to_engine(self, engine, segment):
        """Upload one cached Global NoPE block into `segment.dst_start` on GPU."""
        entry = self.entries[segment.token_hash]
        globals_ = [layer for layer in engine.layers if not layer.local]
        if len(globals_) != len(entry.global_layers):
            raise RuntimeError("Mismatched global layer count in BlockKvStore")
        for layer, (data, scale) in zip(globals_, entry.global_layers):
            data_ptr = C.c_void_p(layer.kv.value + segment.dst_start * 256)
            scale_ptr = C.c_void_p(
                layer.kv.value + layer.cap * 256 + segment.dst_start * 32
            )
            engine.g.put(data, data_ptr)
            engine.g.put(scale, scale_ptr)
