"""Pageable weight and KV snapshots for single-device Glimmer INT4 engines."""

import gc
import time
from dataclasses import dataclass
from pathlib import Path

from .host_prefix import HostPrefix, reusable
from .warm_sleep import (
    available_ram_mib,
    default_warm_sleep_enabled,
    enough_warm_ram,
)

try:
    import torch
except ImportError:
    torch = None


__all__ = [
    "Sm86HostPrefix",
    "Sm86WarmSnapshot",
    "available_ram_mib",
    "default_warm_sleep_enabled",
    "enough_warm_ram",
]

DEFAULT_BUDGET = 4096 << 20
MIN_TOKENS = 16384
SLEEP_MIN_TOKENS = 1024
MIN_GAIN = 4096


def _path(path):
    return None if path is None else str(Path(path).resolve())


def _host(tensor):
    # copy=True also makes CPU-backed engines independent of their snapshots.
    try:
        return tensor.detach().to("cpu", non_blocking=False, copy=True)
    except RuntimeError as exc:
        # The CPU allocator can still lose a race after the RAM check.
        if "DefaultCPUAllocator" in str(exc) or isinstance(
            exc, getattr(torch, "OutOfMemoryError", ())
        ):
            raise MemoryError from exc
        raise


def _blank(source):
    # Reuse the actual backend classes without importing kernels.so or running
    # any shard readers, CUDA packing kernels or graph constructors.
    cls = type(source)
    return cls.__new__(cls)


def _copy_weights(inner, move):
    """Whitelist immutable state. Never shallow-copy a live graph or KV owner."""

    def fields(src, names):
        dst = _blank(src)
        for name in names:
            setattr(dst, name, move(getattr(src, name)))
        return dst

    def linear(src):
        dst = fields(src, ("w", "meta", "mt"))
        dst.bits, dst.n, dst.k = src.bits, src.n, src.k
        dst.cached = (
            move(src.cached) if getattr(src, "cached", None) is not None else None
        )
        if not dst.bits:
            dst.fast, dst.warps = src.fast, src.warps
        return dst

    result = _blank(inner)
    source = inner.stages[0]
    stage = fields(source, ("trig",))
    result.stages = [stage]
    result.prefill_bytes = list(getattr(inner, "prefill_bytes", [0]))
    stage.embed = fields(source.embed, ("q", "z", "s"))
    stage.head = linear(source.head)
    stage.fast_attn = getattr(source, "fast_attn", True)
    stage.local_cap = source.local_cap
    stage.kv_mode = getattr(source, "kv_mode", "static")
    stage.layers = []
    for block in source.layers:
        layer = fields(block, ("pre", "post", "middle", "end", "next"))
        layer.i, layer.window, layer.cap = block.i, block.window, block.cap
        for name in ("qkvg", "out", "gu", "down"):
            setattr(layer, name, linear(getattr(block, name)))
        stage.layers.append(layer)

    src = inner.draft
    result.draft = None
    if src is not None:
        draft = fields(
            src, ("rank", "pred", "succ", "hidden", "norm", "kn", "ids", "cq", "arange")
        )
        result.draft = draft
        draft.fc, draft.kv = linear(src.fc), linear(src.kv)
        draft.head = stage.head if src.head is source.head else linear(src.head)
        draft.layers = []
        for block in src.layers:
            layer = fields(block, ("pre", "post", "qn", "kn", "qkn"))
            for name in ("qkv", "o", "gu", "down"):
                setattr(layer, name, linear(getattr(block, name)))
            layer.ca = fields(block.ca, ("base", "kernel"))
            layer.cm = fields(block.cm, ("base", "kernel"))
            draft.layers.append(layer)
    return result


@dataclass
class Sm86WarmSnapshot:
    """A single-device weight image. KV contents belong to Sm86HostPrefix."""

    model_path: str | None
    assistant_path: str | None
    ctx: int
    chunk: int
    device: object
    total_bytes: int
    capture_ms: float
    created_at: float
    _inner: object
    _kv_specs: tuple
    _draft_spec: tuple | None

    @property
    def head_shared(self):
        return (
            self._inner is not None
            and self._inner.draft is not None
            and self._inner.draft.head is self._inner.stages[0].head
        )

    @classmethod
    def capture(cls, engine, reserve_gib=8, *, model_path=None, assistant_path=None):
        """Pass paths explicitly for adapters that don't retain constructor paths."""
        inner = getattr(engine, "inner", None)
        if torch is None or inner is None or len(inner.stages) != 1:
            return None
        start = time.perf_counter()
        if model_path is None:
            model_path = getattr(engine, "model_path", getattr(engine, "model", None))
        if assistant_path is None:
            assistant_path = getattr(
                engine, "assistant_path", getattr(engine, "assistant", None)
            )

        total = 0

        def measure(tensor):
            nonlocal total
            total += tensor.nbytes
            return tensor

        # Use the exact same traversal for admission, download and upload.
        _copy_weights(inner, measure)
        if not enough_warm_ram(total, reserve_gib):
            return None
        try:
            weights = _copy_weights(inner, _host)
        except MemoryError:
            return None
        kv_specs = tuple((l.k.shape, l.k.dtype) for l in inner.stages[0].layers)
        draft_spec = None
        if inner.draft is not None:
            cache = inner.draft.cache
            draft_spec = (cache.shape, cache.dtype)
            # propose() overwrites the first mask with a transient anchor.
            weights.draft.ids[0].copy_(weights.draft.ids[-1])
        return cls(
            _path(model_path),
            _path(assistant_path),
            engine.ctx,
            engine.chunk,
            engine.device,
            total,
            (time.perf_counter() - start) * 1000,
            time.time(),
            weights,
            kv_specs,
            draft_spec,
        )

    def matches(self, model_path, assistant_path, ctx, chunk, device):
        return (
            self._inner is not None
            and self.model_path is not None
            and (self._inner.draft is not None) == (assistant_path is not None)
            and self.model_path == _path(model_path)
            and self.assistant_path == _path(assistant_path)
            and self.ctx == ctx
            and self.chunk == chunk
            and self.device == device
        )

    def build_inner(self, device, graphs=True):
        """Wake directly into fresh runtime state, with lazy CUDA graph capture."""
        if self._inner is None:
            raise RuntimeError("Warm snapshot has been released")
        if device != self.device:
            raise ValueError("Warm snapshot device mismatch")
        cuda = isinstance(device, int) or torch.device(device).type == "cuda"

        def stream():
            return torch.cuda.Stream(device=device) if cuda else None

        inner = _copy_weights(
            self._inner, lambda t: t.to(device, non_blocking=True, copy=True)
        )
        inner.ctx, inner.chunk = self.ctx, self.chunk
        inner.devices, inner.graphs = (device,), graphs
        inner.pipeline, inner.buffers = False, None
        inner.copy_streams = [stream()]
        inner.prefill_stages, inner.handoff = inner.stages, []
        stage = inner.stages[0]
        stage.dev, stage.ctx = device, self.ctx
        stage.first = stage.last = True
        stage.taps = inner.draft is not None
        stage.transfers, stage.graphs = {}, {}
        stage.stream = stream()
        stage.sample_bufs = stage.vocab = None
        for layer, (shape, dtype) in zip(stage.layers, self._kv_specs, strict=True):
            layer.parallel = layer.tp = None
            if not layer.window and stage.kv_mode != "static":
                shape = (0, 2, 128)
            layer.k = torch.empty(shape, dtype=dtype, device=device)
            layer.v = torch.empty_like(layer.k)
        stage.kv_ptrs = torch.tensor(
            [x.data_ptr() for layer in stage.layers for x in (layer.k, layer.v)],
            device=device,
            dtype=torch.long,
        )
        stage.kv_caps = torch.tensor(
            [layer.cap for layer in stage.layers for _ in range(2)],
            device=device,
            dtype=torch.int32,
        )
        if stage.kv_mode != "static":
            from .sm86_kv import install

            install(stage)
            inner.elastic_kv = True
        draft = inner.draft
        if draft is not None:
            draft.d, draft.stage = device, stage
            draft.graph = draft.vocab = None
            draft.origin = 0
            draft.bias = torch.zeros(1, device=device, dtype=torch.long)
            shape, dtype = self._draft_spec
            draft.cache = torch.empty(shape, device=device, dtype=dtype)
            for i, layer in enumerate(draft.layers):
                layer.cache = draft.cache[i]
                layer.k, layer.v = layer.cache.unbind(0)
        if cuda:
            torch.cuda.synchronize(device)
        return inner

    def release(self):
        self._inner = None
        self.total_bytes = 0
        gc.collect()


@dataclass
class _DraftKV:
    origin: int
    bias: object
    cache: object


@dataclass
class _Prefix:
    tokens: tuple
    written: int
    local_cap: int
    draft_floor: int
    draft_key: object
    layout: tuple
    local: list
    global_kv: list
    draft: _DraftKV | None
    size: int
    from_sleep: bool


def _draft_key(engine):
    # Sm86Engine._draft_key is the live Proposer. Holding it would keep the
    # entire stage on the GPU, and its identity changes on every wake.
    draft = engine.inner.draft
    key = getattr(engine, "_draft_key", draft)
    if key is draft:
        return (draft is not None, _path(getattr(engine, "assistant_path", None)))
    return key if isinstance(key, (str, int, bytes, type(None))) else id(key)


def _layout(engine):
    def spec(t):
        return t.shape, t.dtype

    draft = engine.inner.draft
    return (
        _path(getattr(engine, "model_path", None)),
        tuple(
            (True, layer.cap, spec(layer.k), spec(layer.v))
            if layer.window
            else (False, engine.ctx, spec(layer.k[:0]), spec(layer.v[:0]))
            for layer in engine.inner.stages[0].layers
        ),
        None if draft is None else (spec(draft.cache), spec(draft.bias)),
    )


def _regions(engine, count):
    local, global_kv = [], []
    for layer in engine.inner.stages[0].layers:
        if layer.window:
            local.append((layer.k, layer.v))
        else:
            global_kv.append((layer.k[:count], layer.v[:count]))
    return local, global_kv


class Sm86HostPrefix(HostPrefix):
    """Byte-bounded LRU of complete local rings and committed global/draft rows."""

    def __init__(self, budget=None, *, budget_bytes=None):
        # Share G16's QALT_HOST_PREFIX_MIB parsing and saved/slots bookkeeping.
        super().__init__(budget_bytes if budget is None else budget)

    @property
    def budget(self):
        return self.budget_bytes

    @budget.setter
    def budget(self, value):
        self.budget_bytes = max(0, int(value))
        self._make_room(0)

    def _make_room(self, size):
        while self.slots and self.used_bytes + size > self.budget:
            self.used_bytes -= self.slots.popleft().size

    def save(self, engine):
        return self._archive_live(engine)

    def archive_for_sleep(self, engine, min_tokens=SLEEP_MIN_TOKENS):
        return self._archive_live(engine, min_tokens=min_tokens, from_sleep=True)

    def _archive_live(self, engine, *, min_tokens=MIN_TOKENS, from_sleep=False):
        if torch is None or not self.budget or engine.inner is None:
            return 0
        count = len(engine.previous)
        draft = engine.inner.draft
        if (
            count < min_tokens
            or engine.previous_draft != getattr(engine, "_draft_key", draft)
            or count > engine.ctx
        ):
            return 0
        tokens = tuple(engine.previous)
        layout = _layout(engine)
        key = _draft_key(engine)
        for i, slot in enumerate(self.slots):
            if (
                slot.layout == layout
                and slot.local_cap == engine.local_cap
                and slot.draft_key == key
                and slot.tokens == tokens
                and slot.written == engine.written
                and slot.draft_floor == engine.draft_floor
            ):
                slot.from_sleep |= from_sleep
                del self.slots[i]
                self.slots.append(slot)
                return 0

        local, global_kv = _regions(engine, count)
        if any(len(k) != count or len(v) != count for k, v in global_kv):
            return 0
        size = sum(k.nbytes + v.nbytes for k, v in local + global_kv)
        if draft is not None:
            rows = count - draft.origin
            if not 0 <= rows <= draft.cache.size(2):
                return 0
            active = draft.cache[:, :, :rows]
            size += active.nbytes + draft.bias.nbytes
        avail = available_ram_mib()
        if size > self.budget or (avail is not None and avail << 20 < size + (4 << 30)):
            return 0

        self._make_room(size)
        try:
            backup = None
            if draft is not None:
                backup = _DraftKV(draft.origin, _host(draft.bias), _host(active))
            slot = _Prefix(
                tokens,
                engine.written,
                engine.local_cap,
                engine.draft_floor,
                key,
                layout,
                [(_host(k), _host(v)) for k, v in local],
                [(_host(k), _host(v)) for k, v in global_kv],
                backup,
                size,
                from_sleep,
            )
        except MemoryError:
            return 0
        self.slots.append(slot)
        self.used_bytes += size
        return size

    def maybe_restore(self, engine, prompt, current_cached):
        return self._restore(engine, prompt, current_cached, archive_live=False)

    def _restore(self, engine, prompt, current_cached, *, archive_live):
        if not self.slots or engine.inner is None:
            return None
        start = time.perf_counter()
        layout, key = _layout(engine), _draft_key(engine)
        best, index = 0, None
        for i, slot in enumerate(self.slots):
            if (
                slot.local_cap != engine.local_cap
                or slot.draft_key != key
                or slot.layout != layout
            ):
                continue
            minimum = (
                SLEEP_MIN_TOKENS
                if slot.from_sleep and current_cached == 0
                else current_cached + MIN_GAIN
            )
            if min(len(slot.tokens), len(prompt) - 1) < minimum:
                continue
            hit = reusable(
                slot.tokens, prompt, slot.written, slot.local_cap, slot.draft_floor
            )
            if hit >= minimum and hit >= best:
                best, index = hit, i
        if index is None:
            return None

        slot = self.slots[index]
        local, global_kv = _regions(engine, len(slot.tokens))
        copies = []
        for target, saved in ((local, slot.local), (global_kv, slot.global_kv)):
            if len(target) != len(saved):
                return None
            for dst, src in zip(target, saved):
                copies.extend(zip(dst, src, strict=True))
        draft = engine.inner.draft
        if draft is not None:
            rows = len(slot.tokens) - slot.draft.origin
            copies.append((draft.cache[:, :, :rows], slot.draft.cache))
            copies.append((draft.bias, slot.draft.bias))
        if any(dst.shape != src.shape or dst.dtype != src.dtype for dst, src in copies):
            return None

        if archive_live:
            # Select first. Archiving into a full LRU could evict the best hit.
            del self.slots[index]
            self.used_bytes -= slot.size
            self.save(engine)

        # A failed transfer must never leave a partially overwritten prefix valid.
        engine.previous, engine.previous_draft = (), None
        engine.written = engine.draft_floor = 0
        if getattr(engine, "edit_cache", None) is not None:
            engine.edit_cache.windows.clear()
        for dst, src in copies:
            dst.copy_(src, non_blocking=True)
        if copies and copies[0][0].is_cuda:
            torch.cuda.synchronize(copies[0][0].device)
        if draft is not None:
            draft.origin = slot.draft.origin
        engine.previous, engine.previous_draft = (
            slot.tokens,
            getattr(engine, "_draft_key", draft),
        )
        engine.written, engine.draft_floor = slot.written, slot.draft_floor
        if not archive_live:
            del self.slots[index]
            self.slots.append(slot)
        return best, slot.size, (time.perf_counter() - start) * 1000

    def swap(self, engine, prompt, cached):
        """G16-compatible combined operation for callers using HostPrefix.swap."""
        result = self._restore(engine, prompt, cached, archive_live=cached == 0)
        if result is not None:
            return result[0], "restore", result[1]
        size = 0 if cached else self.save(engine)
        return cached, "save" if size else None, size

    def clear(self):
        self.saved = None
