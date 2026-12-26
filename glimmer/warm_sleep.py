"""Host-RAM warm sleep snapshots for pre-repacked Glimmer GPU weights."""

import ctypes as C
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .sm120 import P, Z, check

SLAB_BYTES = 256 << 20
STAGING_BYTES = 32 << 20
DEFAULT_RESERVE_GIB = 8
AUTO_ENABLE_TOTAL_RAM_MIB = 40960


def memory_status_mib():
    """Return (total_mib, avail_mib) of physical RAM, or (None, None)."""
    if sys.platform != "win32":
        if sys.platform.startswith("linux"):
            try:
                meminfo = {}
                with open("/proc/meminfo", encoding="ascii", errors="ignore") as f:
                    for line in f:
                        key, _, rest = line.partition(":")
                        if key in ("MemTotal", "MemAvailable"):
                            parts = rest.split()
                            if parts:
                                meminfo[key] = int(parts[0])
                        if len(meminfo) == 2:
                            break
                if "MemTotal" in meminfo and "MemAvailable" in meminfo:
                    return meminfo["MemTotal"] >> 10, meminfo["MemAvailable"] >> 10
            except (OSError, ValueError):
                pass
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            avail = os.sysconf("SC_AVPHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (pages * page_size) >> 20, (avail * page_size) >> 20
        except (OSError, ValueError, AttributeError):
            return None, None
    status = (C.c_uint64 * 8)()
    status[0] = C.sizeof(status)
    if not C.windll.kernel32.GlobalMemoryStatusEx(C.byref(status)):
        return None, None
    return int(status[1] >> 20), int(status[2] >> 20)


def total_ram_mib():
    return memory_status_mib()[0]


def available_ram_mib():
    return memory_status_mib()[1]


def enough_warm_ram(needed_bytes, reserve_gib=DEFAULT_RESERVE_GIB):
    avail_mib = available_ram_mib()
    if avail_mib is None:
        return True
    needed_mib = (int(needed_bytes) + (1 << 20) - 1) >> 20
    return avail_mib >= needed_mib + int(reserve_gib) * 1024


def default_warm_sleep_enabled():
    raw = os.environ.get("QALT_WARM_SLEEP")
    if raw is not None and raw.strip():
        val = raw.strip().lower()
        if val in ("0", "false", "off", "no"):
            return False
        if val in ("1", "true", "on", "yes"):
            return True
    total = total_ram_mib()
    return total is not None and total >= AUTO_ENABLE_TOTAL_RAM_MIB


def _iter_linear_buffers(prefix, linear):
    yield f"{prefix}.w", linear.w
    yield f"{prefix}.ws", linear.ws
    if getattr(linear, "long", False):
        yield f"{prefix}.swizzled", linear.swizzled
    yield f"{prefix}.mult", linear.mult
    activation = getattr(linear, "activation", None)
    if activation is not None and activation.value:
        yield f"{prefix}.activation", activation
    order = getattr(linear, "order", None)
    if order is not None and order.value:
        yield f"{prefix}.order", order


def iter_weight_buffers(engine):
    """Deterministically yield (key, device_ptr) for every immutable weight buffer."""
    yield "trig", engine.trig
    yield from _iter_linear_buffers("embedding", engine.embedding)
    yield from _iter_linear_buffers("head", engine.head)
    yield "norm", engine.norm
    for i, layer in enumerate(engine.layers):
        lp = f"layers.{i}"
        for name in ("qkv", "o", "gu", "down"):
            yield from _iter_linear_buffers(f"{lp}.{name}", getattr(layer, name))
        for name in ("pre", "post", "middle", "end"):
            yield f"{lp}.{name}", getattr(layer, name)
    draft = getattr(engine, "draft", None)
    if draft is not None:
        yield "draft.rank", draft.rank
        yield "draft.pred", draft.pred
        yield "draft.succ", draft.succ
        yield from _iter_linear_buffers("draft.fc", draft.fc)
        yield "draft.hidden", draft.hidden
        yield "draft.norm", draft.norm
        for i, layer in enumerate(draft.layers):
            dp = f"draft.layers.{i}"
            for name in ("qn", "kn", "pre", "post"):
                yield f"{dp}.{name}", getattr(layer, name)
            for ci, (base_p, proj_p) in enumerate(layer.conv):
                yield f"{dp}.conv.{ci}.0", base_p
                yield f"{dp}.conv.{ci}.1", proj_p
            for name in ("kv", "qkv", "o", "gu", "down"):
                yield from _iter_linear_buffers(f"{dp}.{name}", getattr(layer, name))
        if draft.head is not None:
            yield from _iter_linear_buffers("draft.head", draft.head)


def collect_linear_alphas(engine):
    alphas = {}
    for key, obj in (("embedding", engine.embedding), ("head", engine.head)):
        if getattr(obj, "long", False):
            alphas[key] = float(obj.alpha.value)
    for i, layer in enumerate(engine.layers):
        for name in ("qkv", "o", "gu", "down"):
            lin = getattr(layer, name)
            if getattr(lin, "long", False):
                alphas[f"layers.{i}.{name}"] = float(lin.alpha.value)
    draft = getattr(engine, "draft", None)
    if draft is not None:
        if getattr(draft.fc, "long", False):
            alphas["draft.fc"] = float(draft.fc.alpha.value)
        for i, layer in enumerate(draft.layers):
            for name in ("kv", "qkv", "o", "gu", "down"):
                lin = getattr(layer, name)
                if getattr(lin, "long", False):
                    alphas[f"draft.layers.{i}.{name}"] = float(lin.alpha.value)
        if draft.head is not None and getattr(draft.head, "long", False):
            alphas["draft.head"] = float(draft.head.alpha.value)
    return alphas


def _pack_slabs_tight(items, slab_bytes=SLAB_BYTES):
    """Plan slabs packing sequentially up to slab_bytes per slab."""
    entries = {}
    slab_sizes = []
    cur_idx = -1
    cur_off = 0
    for key, size in items:
        size = int(size)
        if size <= 0:
            raise ValueError(f"Invalid buffer size for {key}: {size}")
        if size >= slab_bytes:
            slab_sizes.append(size)
            idx = len(slab_sizes) - 1
            entries[key] = (idx, 0, size)
            cur_idx = -1
            cur_off = 0
            continue
        if cur_idx < 0 or cur_off + size > slab_bytes:
            slab_sizes.append(size)
            cur_idx = len(slab_sizes) - 1
            cur_off = size
            entries[key] = (cur_idx, 0, size)
        else:
            entries[key] = (cur_idx, cur_off, size)
            cur_off += size
            slab_sizes[cur_idx] = cur_off
    return entries, slab_sizes


@dataclass
class WarmConfig:
    model_path: str
    ctx: int
    chunk: int
    has_lt: bool
    has_draft: bool
    has_draft_head: bool
    grouped: bool
    residual_draft: bool
    native_attention: bool
    v160_attention: bool

    def matches(
        self,
        *,
        model_path,
        ctx,
        has_draft,
        grouped,
        residual_draft,
        native_attention,
        v160_attention,
        chunk=None,
    ):
        if (
            self.model_path != str(Path(model_path).resolve())
            or self.ctx != int(ctx)
            or self.has_draft != bool(has_draft)
            or self.grouped != bool(grouped)
            or self.residual_draft != bool(residual_draft)
            or self.native_attention != bool(native_attention)
            or self.v160_attention != bool(v160_attention)
        ):
            return False
        return chunk is None or self.chunk == int(chunk)


class WarmSnapshot:
    """Pageable host-RAM backup of all pre-repacked immutable GPU weight buffers."""

    def __init__(
        self,
        config,
        alphas,
        draft_excluded,
        entries,
        slabs,
        total_bytes,
    ):
        self.config = config
        self.alphas = alphas
        self.draft_excluded = draft_excluded
        self.entries = entries
        self.slabs = slabs
        self.total_bytes = int(total_bytes)

    @property
    def chunk(self):
        return self.config.chunk

    @property
    def has_lt(self):
        return self.config.has_lt

    @property
    def has_draft_head(self):
        return self.config.has_draft_head

    def matches(self, **cfg):
        return self.config.matches(**cfg)

    def release(self):
        self.slabs.clear()
        self.entries.clear()
        self.alphas.clear()
        self.total_bytes = 0

    @classmethod
    def capture(cls, engine, reserve_gib=DEFAULT_RESERVE_GIB):
        g = getattr(engine, "g", None)
        if g is None or not isinstance(getattr(g, "buffer_sizes", None), dict):
            return None
        model_path = getattr(engine, "model_path", None)
        if not isinstance(model_path, (str, os.PathLike)):
            return None
        t0 = time.perf_counter()
        raw_items = list(iter_weight_buffers(engine))
        items = []
        ptrs = {}
        for key, ptr in raw_items:
            size = g.buffer_sizes.get(ptr.value)
            if size is None:
                return None
            items.append((key, size))
            ptrs[key] = ptr
        total_bytes = sum(size for _, size in items)
        if not enough_warm_ram(total_bytes, reserve_gib=reserve_gib):
            return None

        entries, slab_sizes = _pack_slabs_tight(items, SLAB_BYTES)
        slabs = None
        staging = [None, None]
        events = [None, None]
        pending = [None, None]
        try:
            slabs = [np.empty(sz, dtype=np.uint8) for sz in slab_sizes]
            staging[0] = g.alloc_pinned_bytes(STAGING_BYTES)
            staging[1] = g.alloc_pinned_bytes(STAGING_BYTES)
            events[0] = g.create_event()
            events[1] = g.create_event()
            g.sync()
            op_idx = 0
            for key, size in items:
                slab_idx, base_off, _ = entries[key]
                slab_addr = slabs[slab_idx].ctypes.data
                src_addr = ptrs[key].value
                done = 0
                while done < size:
                    take = min(STAGING_BYTES, size - done)
                    slot = op_idx & 1
                    if pending[slot] is not None:
                        g.sync_event(events[slot])
                        dst_addr, prev_take = pending[slot]
                        C.memmove(dst_addr, staging[slot].value, prev_take)
                        pending[slot] = None
                    check(
                        g.d.cuMemcpyDtoHAsync_v2(
                            staging[slot],
                            P(src_addr + done),
                            Z(take),
                            g.stream,
                        ),
                        "warm_sleep_d2h",
                    )
                    g.record_event(events[slot])
                    pending[slot] = (slab_addr + base_off + done, take)
                    done += take
                    op_idx += 1
            for slot in (0, 1):
                if pending[slot] is not None:
                    g.sync_event(events[slot])
                    dst_addr, prev_take = pending[slot]
                    C.memmove(dst_addr, staging[slot].value, prev_take)
                    pending[slot] = None
        except MemoryError:
            return None
        finally:
            for slot in (0, 1):
                if pending[slot] is not None:
                    try:
                        g.sync_event(events[slot])
                    except RuntimeError:
                        pass
            for ev in events:
                if ev is not None:
                    g.destroy_event(ev)
            for buf in staging:
                if buf is not None:
                    g.free_pinned_bytes(buf)

        draft = getattr(engine, "draft", None)
        cfg = WarmConfig(
            model_path=str(Path(model_path).resolve()),
            ctx=int(engine.ctx),
            chunk=int(engine.chunk),
            has_lt=getattr(g, "lt", None) is not None,
            has_draft=draft is not None,
            has_draft_head=draft is not None and draft.head is not None,
            grouped=bool(engine.grouped),
            residual_draft=bool(engine.residual_draft),
            native_attention=bool(engine.native_attention),
            v160_attention=bool(engine.v160_attention),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"warm snapshot captured: {total_bytes / (1 << 30):.2f} GiB in {elapsed_ms:.0f} ms",
            flush=True,
        )
        return cls(
            config=cfg,
            alphas=collect_linear_alphas(engine),
            draft_excluded=draft.excluded if draft is not None else None,
            entries=entries,
            slabs=slabs,
            total_bytes=total_bytes,
        )


class WarmUploader:
    """Double-buffered pinned-staging H2D uploader for waking from WarmSnapshot."""

    def __init__(self, gpu, snapshot):
        self.g = gpu
        self.snapshot = snapshot
        self.staging = [None, None]
        self.events = [None, None]
        self.pending = [False, False]
        self.op_idx = 0
        self.consumed = set()

    def __enter__(self):
        self.staging[0] = self.g.alloc_pinned_bytes(STAGING_BYTES)
        self.staging[1] = self.g.alloc_pinned_bytes(STAGING_BYTES)
        self.events[0] = self.g.create_event()
        self.events[1] = self.g.create_event()
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            for slot in (0, 1):
                if self.pending[slot]:
                    self.g.sync_event(self.events[slot])
                    self.pending[slot] = False
        finally:
            for ev in self.events:
                if ev is not None:
                    self.g.destroy_event(ev)
            for buf in self.staging:
                if buf is not None:
                    self.g.free_pinned_bytes(buf)
        return False

    def has(self, key):
        return key in self.snapshot.entries

    def size_of(self, key):
        return self.snapshot.entries[key][2]

    def restore(self, key, dst_ptr, expected_size):
        if key not in self.snapshot.entries:
            raise KeyError(f"Missing warm snapshot entry: {key}")
        slab_idx, base_off, size = self.snapshot.entries[key]
        if int(size) != int(expected_size):
            raise ValueError(
                f"Warm snapshot size mismatch for {key}: {size} != {expected_size}"
            )
        if key in self.consumed:
            raise RuntimeError(f"Duplicate warm restore for {key}")
        self.consumed.add(key)
        slab_addr = self.snapshot.slabs[slab_idx].ctypes.data + base_off
        dst_addr = dst_ptr.value
        done = 0
        g = self.g
        while done < size:
            take = min(STAGING_BYTES, size - done)
            slot = self.op_idx & 1
            if self.pending[slot]:
                g.sync_event(self.events[slot])
                self.pending[slot] = False
            C.memmove(self.staging[slot].value, slab_addr + done, take)
            check(
                g.d.cuMemcpyHtoDAsync_v2(
                    P(dst_addr + done),
                    self.staging[slot],
                    Z(take),
                    g.stream,
                ),
                "warm_wake_h2d",
            )
            g.record_event(self.events[slot])
            self.pending[slot] = True
            done += take
            self.op_idx += 1

    def restore_alloc(self, key):
        size = self.size_of(key)
        ptr = self.g.alloc(size)
        self.restore(key, ptr, size)
        return ptr

    def finish(self):
        for slot in (0, 1):
            if self.pending[slot]:
                self.g.sync_event(self.events[slot])
                self.pending[slot] = False
        self.g.sync()
        expected = set(self.snapshot.entries)
        if self.consumed != expected:
            missing = sorted(expected - self.consumed)[:5]
            raise RuntimeError(
                f"Incomplete warm restore: {len(missing)} missing (e.g. {missing})"
            )
