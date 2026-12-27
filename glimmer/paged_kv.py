"""CUDA VMM-backed global NVFP4 KV planes and local rings with stable addresses.

Use on the CUDA owner thread, outside graph capture. The physical mappings
belong to this arena, never to GPU.buffers. Release them before the context.
"""

import ctypes as C
from operator import index

from .sm120 import I, P, Z

_U64 = C.c_uint64
_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED = 102
_DEVICE = 1
_PINNED = 1
_READ_WRITE = 3
_LAYERS = 13
_DATA = 256
_SCALE = 32


class _Location(C.Structure):
    _fields_ = [("type", I), ("id", I)]


class _AllocationProp(C.Structure):
    _fields_ = [
        ("type", I),
        ("requestedHandleTypes", I),
        ("location", _Location),
        ("win32HandleMetaData", P),
        ("allocFlags", C.c_ubyte * 8),
    ]


class _AccessDesc(C.Structure):
    _fields_ = [("location", _Location), ("flags", I)]


def _check(rc, op):
    if rc:
        error = MemoryError if rc == 2 else RuntimeError
        raise error(f"Paged KV {op} failed with CUDA status {rc}")


class _Arena:
    """One virtual reservation, backed by equal-sized physical mappings."""

    def __init__(self, g):
        self.g = g
        d = g.d
        supported = I()
        _check(
            d.cuDeviceGetAttribute(
                C.byref(supported), _VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, 0
            ),
            "cuDeviceGetAttribute",
        )
        if not supported.value:
            raise RuntimeError("CUDA device lacks virtual memory management")
        # The SM120 GPU class uses logical CUDA device zero. Do not request
        # exportable handles or rely on IPC or host memory.
        loc = _Location(_DEVICE, 0)
        self._prop = _AllocationProp(_PINNED, 0, loc)
        self._access = _AccessDesc(loc, _READ_WRITE)
        size = Z()
        _check(
            d.cuMemGetAllocationGranularity(C.byref(size), C.byref(self._prop), 0),
            "cuMemGetAllocationGranularity",
        )
        page = self.page_bytes = size.value
        if page < _DATA or page & (page - 1):
            raise RuntimeError("Invalid CUDA VMM page size")

    def _reserve(self, size, *, contiguous=False):
        page = self.page_bytes
        self._reserved = (size + page - 1) // page * page
        self._unit = self._reserved if contiguous else page
        self._base = P()
        self._mapped = set()
        _check(
            self.g.d.cuMemAddressReserve(
                C.byref(self._base), Z(self._reserved), Z(page), _U64(0), _U64(0)
            ),
            "cuMemAddressReserve",
        )

    @property
    def mapped_bytes(self):
        return self._unit * len(self._mapped)

    def _map(self, addr):
        d = self.g.d
        handle = _U64()
        size = Z(self._unit)
        _check(
            d.cuMemCreate(C.byref(handle), size, C.byref(self._prop), _U64(0)),
            "cuMemCreate",
        )
        try:
            _check(
                d.cuMemMap(P(addr), size, Z(0), handle, _U64(0)),
                "cuMemMap",
            )
            self._mapped.add(addr)
            self.g.allocated += self._unit
        finally:
            # A successful map owns a reference until cuMemUnmap. On a
            # failed map this drops the sole remaining physical allocation.
            _check(d.cuMemRelease(handle), "cuMemRelease")

    def _unmap(self, pages):
        for addr in pages:
            _check(self.g.d.cuMemUnmap(P(addr), Z(self._unit)), "cuMemUnmap")
            self._mapped.remove(addr)
            self.g.allocated -= self._unit

    def _grant(self, pages):
        # Adjacent mappings can share one protection call, including across
        # layer boundaries. Holes between the data and scales stay inaccessible.
        step = self._unit
        i = 0
        while i < len(pages):
            start = pages[i]
            end = start + step
            i += 1
            while i < len(pages) and pages[i] == end:
                end += step
                i += 1
            _check(
                self.g.d.cuMemSetAccess(
                    P(start), Z(end - start), C.byref(self._access), Z(1)
                ),
                "cuMemSetAccess",
            )

    def _commit(self, added):
        try:
            for addr in added:
                self._map(addr)
            self._grant(added)
        except BaseException:
            self._unmap(self._mapped.intersection(added))
            raise

    def _free(self):
        _check(
            self.g.d.cuMemAddressFree(self._base, Z(self._reserved)),
            "cuMemAddressFree",
        )
        self._base.value = None


class RingArena(_Arena):
    """Local and draft rings for a slot. Remapping discards all prior contents."""

    def __init__(self, g, size):
        size = index(size)
        if size <= 0:
            raise ValueError("Invalid KV ring size")
        super().__init__(g)
        self._reserve(size, contiguous=True)
        self.ptr = self._base

    def bytes_for(self):
        return self._reserved

    def map(self):
        if not self.ptr.value:
            raise RuntimeError("KV ring arena is closed")
        if not self._mapped:
            self._commit((self.ptr.value,))

    def trim(self):
        """Release backing storage once the slot no longer has a live prefix."""
        if self._mapped:
            self.g.sync()
            self._unmap((self.ptr.value,))

    def close(self):
        if self.ptr.value:
            self.trim()
            self._free()


class PagedKV(_Arena):
    """One slot, one virtual reservation, independently mapped physical pages."""

    def __init__(self, g, ctx):
        self.ctx = index(ctx)
        if self.ctx <= 0:
            raise ValueError("Invalid paged KV context")
        super().__init__(g)
        page = self.page_bytes
        self._scale_start = self.ctx * _DATA
        self._scale_page = self._scale_start // page
        stride = (self.ctx * (_DATA + _SCALE) + page - 1) // page * page
        self.capacity = 0
        self._reserve(stride * _LAYERS)
        self.ptrs = [P(self._base.value + i * stride) for i in range(_LAYERS)]

    def _layout(self, tokens):
        tokens = index(tokens)
        if not 0 <= tokens <= self.ctx:
            raise ValueError("Paged KV request exceeds the slot context")
        if not tokens:
            return 0, 0
        p = self.page_bytes
        return (
            (tokens * _DATA + p - 1) // p,
            (self._scale_start + tokens * _SCALE + p - 1) // p,
        )

    def bytes_for(self, tokens):
        """Physical bytes including scale pages and per-layer alignment."""
        data, scales = self._layout(tokens)
        return (
            (min(data, self._scale_page) + scales - self._scale_page)
            * _LAYERS
            * self.page_bytes
            if scales
            else 0
        )

    def ensure(self, tokens, *, shrink=False):
        """Back a prefix of both planes. Include speculative writes in tokens."""
        if not self._base.value:
            raise RuntimeError("Paged KV arena is closed")
        data, scales = self._layout(tokens)
        if tokens <= self.capacity and (
            not shrink or self.bytes_for(tokens) == self.mapped_bytes
        ):
            return
        p = self.page_bytes
        # An unaligned scale plane can share a page with the end of data.
        offsets = set(range(data))
        offsets.update(range(self._scale_page, scales))
        required = {ptr.value + i * p for ptr in self.ptrs for i in offsets}
        added = sorted(required - self._mapped)
        if added:
            self._commit(added)
        data_end = scales if data >= self._scale_page else data
        self.capacity = min(
            self.ctx,
            data_end * p // _DATA,
            max(0, scales * p - self._scale_start) // _SCALE,
        )
        if shrink and (unused := self._mapped - required):
            self.g.sync()
            self._unmap(unused)

    def close(self):
        if not self._base.value:
            return
        self.ensure(0, shrink=True)
        self._free()
        for ptr in self.ptrs:
            ptr.value = None
