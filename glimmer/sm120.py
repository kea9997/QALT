"""Small single-context CUDA Driver / NVRTC adapter for the Windows G16 backend."""

import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np

P, I, Z = C.c_void_p, C.c_int, C.c_size_t


def check(code, name="CUDA"):
    if code:
        raise RuntimeError(f"{name} error {code}")


_CUBIN_CACHE = {}


def compile_cuda():
    src_path = Path(__file__).with_name("blackwell.cu")
    st = src_path.stat()
    cache_key = (str(src_path.resolve()), st.st_mtime_ns, st.st_size)
    cached = _CUBIN_CACHE.get(cache_key)
    if cached is not None:
        return C.create_string_buffer(cached)
    if sys.platform == "win32":
        root = Path(sys.prefix) / "Lib/site-packages/nvidia/cu13/bin/x86_64"
        with os.add_dll_directory(str(root)):
            _builtins = C.WinDLL(str(next(root.glob("nvrtc-builtins64_*.dll"))))
            lib = C.WinDLL(str(next(root.glob("nvrtc64_*.dll"))))
    else:
        lib = C.CDLL("libnvrtc.so.13")
    prog = P()
    src = src_path.read_bytes()
    check(
        lib.nvrtcCreateProgram(C.byref(prog), src, b"blackwell.cu", 0, None, None),
        "NVRTC",
    )
    opts = (C.c_char_p * 2)(b"-arch=sm_120a", b"-std=c++17")
    try:
        status = lib.nvrtcCompileProgram(prog, len(opts), opts)
        size = Z()
        if status:
            lib.nvrtcGetProgramLogSize(prog, C.byref(size))
            log = C.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(log.value.decode(errors="replace"))
        check(lib.nvrtcGetCUBINSize(prog, C.byref(size)))
        cubin = C.create_string_buffer(size.value)
        check(lib.nvrtcGetCUBIN(prog, cubin))
        _CUBIN_CACHE[cache_key] = cubin.raw
        return cubin
    finally:
        lib.nvrtcDestroyProgram(C.byref(prog))


class GPU:
    def __init__(self):
        self.d = d = (
            C.WinDLL("nvcuda.dll")
            if sys.platform == "win32"
            else C.CDLL("libcuda.so.1")
        )
        check(d.cuInit(0))
        major, minor = I(), I()
        check(d.cuDeviceGetAttribute(C.byref(major), 75, 0))
        check(d.cuDeviceGetAttribute(C.byref(minor), 76, 0))
        if (major.value, minor.value) != (12, 0):
            raise RuntimeError("Select a Blackwell SM120 GPU with CUDA_VISIBLE_DEVICES")
        self.ctx, self.stream, self.module = P(), P(), P()
        check(d.cuDevicePrimaryCtxRetain(C.byref(self.ctx), 0))
        check(d.cuCtxSetCurrent(self.ctx))
        check(d.cuStreamCreate(C.byref(self.stream), 0))
        check(d.cuModuleLoadData(C.byref(self.module), compile_cuda()))
        self.fence = P()
        if sys.platform == "win32" and os.environ.get("QALT_BLOCKING_SYNC") == "1":
            # CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING. Let Windows
            # park the host thread without changing primary-context flags.
            check(d.cuEventCreate(C.byref(self.fence), 1 | 2))
        self.kernels = {}
        self.kv_arenas = []
        self.buffers = []
        self.buffer_sizes = {}
        self.host_buffers = []
        self.graphs = {}
        self.allocated = 0
        # A single graph download carries four timestamps and four lane packets.
        # Only the lanes that participated in this pass consume their own rows.
        self.phase_device = self.alloc(32 + 4 * 17 * 4, zero=True)
        self.receipt = self.pinned(8 + 4 * 17, np.int32)
        self.phase_host = self.receipt[:8].view(np.uint64)
        self.latest_phase = {}

    def packet(self, index):
        if not 0 <= index < 4:
            raise ValueError("Invalid receipt slot")
        start = 8 + index * 17
        return P(self.phase_device.value + 4 * start), self.receipt[start : start + 17]

    def mark(self, index):
        self.launch("phase_clock", 1, 1, self.phase_device, index)
        if index == 3:
            self.download(self.phase_device, self.receipt)

    def publish_phase(self, kind):
        # The existing output fence also covers this tiny pinned buffer.
        a, b, c, d = map(int, self.phase_host)
        if not a or d < a:
            return
        data = {} if kind == "input" else dict(self.latest_phase)
        if kind == "input":
            data["input_ms"] = (d - a) / 1e6
        elif a <= b <= c <= d:
            data.update(
                mode=kind,
                draft_ms=(b - a) / 1e6,
                verify_ms=(c - b) / 1e6,
                kv_ms=(d - c) / 1e6,
            )
        self.latest_phase = data

    def reserve_kv(self, ctx):
        from .paged_kv import PagedKV

        arena = PagedKV(self, ctx)
        self.kv_arenas.append(arena)
        return arena

    def reserve_rings(self, size):
        from .paged_kv import RingArena

        arena = RingArena(self, size)
        self.kv_arenas.append(arena)
        return arena

    def free_memory(self):
        free, total = Z(), Z()
        check(self.d.cuMemGetInfo_v2(C.byref(free), C.byref(total)))
        return free.value

    def alloc(self, size, zero=False):
        size = int(size)
        if size <= 0:
            raise ValueError(size)
        p = P()
        check(self.d.cuMemAlloc_v2(C.byref(p), Z(size)), f"allocating {size} bytes")
        self.buffers.append(p)
        self.buffer_sizes[p.value] = size
        self.allocated += size
        if zero:
            check(self.d.cuMemsetD8_v2(p, 0, Z(size)))
        return p

    def alloc_temp(self, size, zero=False):
        """Allocate a transient device buffer not tracked in self.buffers."""
        size = int(size)
        if size <= 0:
            raise ValueError(size)
        p = P()
        check(
            self.d.cuMemAlloc_v2(C.byref(p), Z(size)),
            f"allocating temp {size} bytes",
        )
        if zero:
            check(self.d.cuMemsetD8_v2(p, 0, Z(size)))
        return p

    def free_temp(self, p):
        """Release a buffer returned by alloc_temp."""
        if p is not None and p.value:
            check(self.d.cuMemFree_v2(p), "freeing temp buffer")
            p.value = None

    def pinned(self, shape, dtype):
        """Host array with a stable address for the lifetime of captured graphs."""
        size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        p = P()
        check(self.d.cuMemHostAlloc(C.byref(p), Z(size), 0), "cuMemHostAlloc")
        self.host_buffers.append(p)
        return np.frombuffer(
            (C.c_ubyte * size).from_address(p.value), dtype=dtype
        ).reshape(shape)

    def upload(self, host, device):
        check(
            self.d.cuMemcpyHtoDAsync_v2(
                device, P(host.ctypes.data), Z(host.nbytes), self.stream
            ),
            "upload",
        )

    def download(self, device, host):
        check(
            self.d.cuMemcpyDtoHAsync_v2(
                P(host.ctypes.data), device, Z(host.nbytes), self.stream
            ),
            "download",
        )

    def put(self, data, dst=None):
        a = np.ascontiguousarray(data)
        p = dst if dst is not None else self.alloc(a.nbytes)
        check(self.d.cuMemcpyHtoD_v2(p, P(a.ctypes.data), Z(a.nbytes)))
        return p

    def get(self, p, shape, dtype):
        self.sync()
        a = np.empty(shape, dtype=dtype)
        check(self.d.cuMemcpyDtoH_v2(P(a.ctypes.data), p, Z(a.nbytes)))
        return a

    def sync(self):
        if self.fence:
            check(self.d.cuEventRecord(self.fence, self.stream))
            check(self.d.cuEventSynchronize(self.fence))
        else:
            check(self.d.cuStreamSynchronize(self.stream))

    def launch(self, name, grid, threads, *args):
        if name not in self.kernels:
            f = P()
            check(
                self.d.cuModuleGetFunction(C.byref(f), self.module, name.encode()), name
            )
            self.kernels[name] = f
        vals = [a if isinstance(a, (P, C.Structure)) else I(int(a)) for a in args]
        pointers = (P * len(vals))(*(C.addressof(a) for a in vals))
        x, y, z = grid if isinstance(grid, tuple) else (grid, 1, 1)
        check(
            self.d.cuLaunchKernel(
                self.kernels[name],
                x,
                y,
                z,
                threads,
                1,
                1,
                0,
                self.stream,
                pointers,
                None,
            ),
            name,
        )

    def replay(self, key, build):
        if key not in self.graphs:
            graph, executable = P(), P()
            check(self.d.cuStreamBeginCapture_v2(self.stream, 0))
            try:
                build()
            finally:
                check(self.d.cuStreamEndCapture(self.stream, C.byref(graph)))
            try:
                check(
                    self.d.cuGraphInstantiateWithFlags(C.byref(executable), graph, Z(0))
                )
            finally:
                check(self.d.cuGraphDestroy(graph))
            self.graphs[key] = executable
        check(self.d.cuGraphLaunch(self.graphs[key], self.stream))

    def alloc_pinned_bytes(self, size):
        """Allocate transient pinned host memory not tracked in host_buffers."""
        size = int(size)
        if size <= 0:
            raise ValueError(size)
        p = P()
        check(self.d.cuMemHostAlloc(C.byref(p), Z(size), 0), "cuMemHostAlloc")
        return p

    def free_pinned_bytes(self, p):
        if p is not None and p.value:
            check(self.d.cuMemFreeHost(p), "cuMemFreeHost")
            p.value = None

    def create_event(self):
        ev = P()
        # CU_EVENT_DISABLE_TIMING = 2
        check(self.d.cuEventCreate(C.byref(ev), 2), "cuEventCreate")
        return ev

    def destroy_event(self, ev):
        if ev is not None and ev.value:
            check(self.d.cuEventDestroy_v2(ev), "cuEventDestroy_v2")
            ev.value = None

    def record_event(self, ev):
        check(self.d.cuEventRecord(ev, self.stream), "cuEventRecord")

    def sync_event(self, ev):
        check(self.d.cuEventSynchronize(ev), "cuEventSynchronize")

    def close(self):
        self.sync()
        for graph in self.graphs.values():
            check(self.d.cuGraphExecDestroy(graph))
        self.graphs.clear()
        for arena in self.kv_arenas:
            arena.close()
        self.kv_arenas.clear()
        for p in self.host_buffers:
            check(self.d.cuMemFreeHost(p))
        self.host_buffers.clear()
        if getattr(self, "lt", None) is not None:
            self.lt.close()
        for p in self.buffers:
            check(self.d.cuMemFree_v2(p))
        self.buffers.clear()
        self.buffer_sizes.clear()
        if self.fence:
            check(self.d.cuEventDestroy_v2(self.fence))
        check(self.d.cuModuleUnload(self.module))
        check(self.d.cuStreamDestroy_v2(self.stream))
        check(self.d.cuDevicePrimaryCtxRelease_v2(0))
