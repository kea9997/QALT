"""Split each FFN along complete 256-channel quantization groups.

The helper GPU computes the first of four FP32 accumulators. Overlap
both directions of the pinned transfer with the three remaining sums.
All work uses one request at a time and the original reduction order.
"""

import copy

import torch

from .ops import I, P, invoke, lib

lib.matrix_partition.argtypes = [I] + [P] * 6 + [I, P]
lib.combine.argtypes = [P] * 4


def remote(q, dev, gate, extra=0):
    obj = copy.copy(q)
    # Every fourth group belongs to the first down-projection sum.
    # The helper also produces a short contiguous buffer of gate outputs
    # for the first few groups of the other three sums.
    if gate:

        def part(x):
            weights = x.view(2, 78, -1)
            extra_ids = [g for g in range(78) if g % 4][:extra]
            groups = list(range(0, 78, 4)) + extra_ids
            return weights[:, groups].contiguous().to(dev)

        obj.n = 2 * 256 * (20 + extra)
    else:

        def part(x):
            return x.view(416, 78, -1)[:, ::4].contiguous().to(dev)

        obj.k = 5120
    obj.w = part(q.w)
    obj.mt = part(q.mt)
    obj.meta = obj.cached = None
    return obj


def part(code, q, x, extra=0, columns=None):
    sh = {1: (16, 19968), 2: (3, 16, 6656), 3: (16, 6656)}
    out = x.new_empty(sh[code], dtype=torch.half if code == 1 else torch.float32)
    tmp = x.new_empty((q.k // 256 * 4224,))
    invoke(lib.matrix_partition, code, q.w, q.mt, x, out, tmp, columns, extra)
    return out


class Bridge:
    def __init__(self, dev, peer, extra=0):
        if type(extra) is not int or not 0 <= extra <= 16:
            raise ValueError("Expected 0 to 16 extra gate groups")
        self.extra = extra
        self.dev = dev
        self.peer = peer
        # The graph pool belongs to the capturing GPU. Every buffer used
        # by the other device must live for the full lifetime of the graph.
        self.y = torch.empty((16, 6656), device=peer, dtype=torch.half)
        self.gu = self.y.new_empty((16 * (5120 + extra * 256),))
        if extra:
            self.tail = self.gu[16 * 5120 :]
            self.host = torch.empty_like(self.tail, device="cpu", pin_memory=True)
            self.columns = torch.empty_like(self.tail, device=dev)
            self.early = torch.cuda.Stream(device=peer)
        self.tmp = self.y.new_empty(26 * 4224)
        self.out = self.y.new_empty((16, 6656), dtype=torch.float32)
        self.rt = torch.cuda.Stream(device=peer)
        self.tx = torch.cuda.Stream(device=dev)
        self.rx = torch.cuda.Stream(device=dev)
        self.first = torch.empty((16, 6656), dtype=torch.float32, device=dev)
        self.send = torch.empty((16, 6656), dtype=torch.half, pin_memory=True)
        self.recv = torch.empty_like(self.send, dtype=torch.float, pin_memory=True)


class Work:
    def __init__(self, layer, b):
        self.b = b
        self.gu = remote(layer.gu, b.peer, True, b.extra)
        self.down = remote(layer.down, b.peer, False)
        self.prepared = torch.cuda.Event()
        self.dispatched = torch.cuda.Event()
        self.received = torch.cuda.Event()
        self.go = torch.cuda.Event()
        self.rdy = torch.cuda.Event()
        self.end = torch.cuda.Event()
        self.rx = torch.cuda.Event()

    def __call__(self, layer, x):
        b = self.b
        if (
            x.shape != (16, 6656)
            or x.dtype != torch.half
            or x.device.index != b.dev
            or not x.is_contiguous()
        ):
            raise ValueError("Expected one contiguous 16-row verification block")
        st = torch.cuda.current_stream()
        self.go.record(st)
        with torch.cuda.stream(b.tx):
            b.tx.wait_event(self.go)
            b.send.copy_(x, non_blocking=True)
            self.rdy.record(b.tx)
        with torch.cuda.stream(b.rt):
            b.rt.wait_event(self.rdy)
            b.y.copy_(b.send, non_blocking=True)
            invoke(
                lib.matrix_partition,
                4,
                self.gu.w,
                self.gu.mt,
                b.y,
                b.gu,
                b.tmp,
                None,
                b.extra,
            )
            if b.extra:
                self.prepared.record(b.rt)
                with torch.cuda.stream(b.early):
                    b.early.wait_event(self.prepared)
                    b.host.copy_(b.tail, non_blocking=True)
                    self.dispatched.record(b.early)
            invoke(
                lib.matrix_partition,
                3,
                self.down.w,
                self.down.mt,
                b.gu,
                b.out,
                b.tmp,
                None,
                0,
            )
            b.recv.copy_(b.out, non_blocking=True)
            self.end.record(b.rt)
        with torch.cuda.stream(b.rx):
            if b.extra:
                b.rx.wait_event(self.dispatched)
                b.columns.copy_(b.host, non_blocking=True)
                self.received.record(b.rx)
            b.rx.wait_event(self.end)
            b.first.copy_(b.recv, non_blocking=True)
            self.rx.record(b.rx)
        # Start the local gate before waiting for the extra columns.
        # Only the final reduction depends on the full FP32 result.
        local = part(1, layer.gu, x, b.extra)
        if b.extra:
            st.wait_event(self.received)
        rest = part(2, layer.down, local, b.extra, b.columns if b.extra else None)
        st.wait_event(self.rx)
        first = b.first
        z = torch.empty_like(x)
        invoke(lib.combine, first, rest, z)
        return z


class TapTransfer:
    """Return a verified feature block to the drafter before the next step.

    Own the remote and pinned buffers outside the captured graph. A separate
    instance per tap keeps writes independent until the graph joins.
    """

    def __init__(self, source, dest):
        self.tx = torch.cuda.Stream(device=source)
        self.rx = torch.cuda.Stream(device=dest)
        self.source = torch.empty((16, 6656), device=source, dtype=torch.half)
        self.host = torch.empty_like(self.source, device="cpu", pin_memory=True)
        self.dest = torch.empty_like(self.source, device=dest)
        self.ready = torch.cuda.Event()
        self.sent = torch.cuda.Event()
        self.done = torch.cuda.Event()

    def start(self, residual):
        self.source.copy_(residual)
        self.ready.record()
        with torch.cuda.stream(self.tx):
            self.tx.wait_event(self.ready)
            self.host.copy_(self.source, non_blocking=True)
            self.sent.record(self.tx)
        with torch.cuda.stream(self.rx):
            self.rx.wait_event(self.sent)
            self.dest.copy_(self.host, non_blocking=True)
            self.done.record(self.rx)
        return self.dest
