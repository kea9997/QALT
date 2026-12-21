"""Two-rank tensor parallelism for Glimmer's 16-token verifier.

Each layer owns its residual and KV. The remote rank keeps permanent row
shards. Two pinned buffers cross the PCIe host bridge without peer access.
Only one request may use a stage's transport buffers at a time.
"""

import copy

import torch

from .ops import I, P, gate, invoke, lib
from .share import Bridge, Work

lib.tp_partial.argtypes = [I] + [P] * 6 + [I, P]
lib.tp_gate_prefix.argtypes = [P] * 5 + [I, P]


class Exchange:
    """The owner's compute stream forks a transfer and rejoins before reuse."""

    def __init__(self, dev, peer, k, n, partial=0):
        self.dev, self.peer = dev, peer
        self.tx = torch.cuda.Stream(device=dev)
        self.rt = torch.cuda.Stream(device=peer)
        self.rx = torch.cuda.Stream(device=dev)
        self.x = torch.empty((16, k), dtype=torch.half, device=peer)
        self.scratch = self.x.new_empty(k // 256 * 4224)
        self.partial = partial
        if partial:
            self.gu = self.x.new_empty((16, partial * 256))
        dtype = torch.float32 if partial else torch.half
        self.y = self.x.new_empty((16, n), dtype=dtype)
        self.result = torch.empty((16, n), dtype=dtype, device=dev)
        self.src = torch.empty_like(self.x, device="cpu", pin_memory=True)
        self.dst = torch.empty_like(self.y, device="cpu", pin_memory=True)


def slice_rows(q, dev, ranges):
    # Row ranges are 16-output tiles in the native tensor core layout.
    if q.bits != 16 or any(
        not 0 <= i < j <= q.n or i % 16 or j % 16 for i, j in ranges
    ):
        raise ValueError("Expected aligned INT4 rows")
    r = copy.copy(q)

    def take(t):
        parts = [t[i // 16 : j // 16] for i, j in ranges]
        return (parts[0] if len(parts) == 1 else torch.cat(parts)).to(dev)

    r.n = sum(j - i for i, j in ranges)
    r.w = take(q.w.view(q.n // 16, -1)).reshape(r.n, -1)
    r.mt = take(q.mt)
    r.meta = r.cached = None
    return r


class Rows:
    def __init__(self, q, b, ranges, fused=False):
        self.b = b
        self.peer = slice_rows(q, b.peer, ranges)
        self.fused = fused
        if (self.peer.n, self.peer.k) != (
            b.partial * 512 if b.partial else b.y.shape[1] * (2 if fused else 1),
            b.x.shape[1],
        ):
            raise ValueError("Invalid TP shard dimensions")
        self.go, self.sent, self.done, self.ready = [
            torch.cuda.Event() for _ in range(4)
        ]

    def start(self, x):
        b, q = self.b, self.peer
        if (
            x.shape != b.x.shape
            or x.device.index != b.dev
            or x.dtype != torch.half
            or not x.is_contiguous()
            or torch.cuda.current_device() != b.dev
        ):
            raise ValueError("Expected 16 contiguous FP16 rows on the owner")
        st = torch.cuda.current_stream()
        self.go.record(st)
        with torch.cuda.stream(b.tx):
            b.tx.wait_event(self.go)
            b.src.copy_(x, non_blocking=True)
            self.sent.record(b.tx)
        with torch.cuda.stream(b.rt):
            b.rt.wait_event(self.sent)
            b.x.copy_(b.src, non_blocking=True)
            if b.partial:
                invoke(
                    lib.tp_partial, 4, q.w, q.mt, b.x, b.gu, b.scratch, None, b.partial
                )
                invoke(
                    lib.tp_partial,
                    3,
                    self.down.w,
                    self.down.mt,
                    b.gu,
                    b.y,
                    b.scratch,
                    None,
                    b.partial,
                )
            else:
                invoke(
                    lib.plane4,
                    q.w,
                    q.mt,
                    b.x,
                    b.y,
                    b.scratch,
                    q.n,
                    q.k,
                    16,
                    int(self.fused),
                    16,
                )
            b.dst.copy_(b.y, non_blocking=True)
            self.done.record(b.rt)
        with torch.cuda.stream(b.rx):
            b.rx.wait_event(self.done)
            b.result.copy_(b.dst, non_blocking=True)
            self.ready.record(b.rx)

    def join(self):
        torch.cuda.current_stream().wait_event(self.ready)
        return self.b.result


class Partial(Rows):
    """Move groups 0,4,8,... to the peer and resume that K lane locally."""

    def __init__(self, layer, b):
        m = b.partial
        ranges = [
            (i * 256, (i + 1) * 256) for j in (0, 78) for i in range(j, j + 4 * m, 4)
        ]
        super().__init__(layer.gu, b, ranges, True)
        q = layer.down
        self.down = copy.copy(q)

        def subset(t):
            return t.view(416, 78, -1)[:, : 4 * m : 4].contiguous().to(b.peer)

        self.down.w = subset(q.w)
        self.down.mt = subset(q.mt)
        self.down.k = m * 256
        self.down.cached = self.down.meta = None

    def __call__(self, layer, x):
        self.start(x)
        local = x.new_empty((16, 19968))
        tmp = x.new_empty(78 * 4224)
        out = torch.empty_like(x)
        invoke(
            lib.tp_partial,
            1,
            layer.gu.w,
            layer.gu.mt,
            x,
            local,
            tmp,
            None,
            self.b.partial,
        )
        first = self.join()
        invoke(
            lib.tp_partial,
            2,
            layer.down.w,
            layer.down.mt,
            local,
            out,
            tmp,
            first,
            self.b.partial,
        )
        return out


class Prefix:
    """SwiGLU channels are split at group boundaries before the down projection."""

    def __init__(self, layer, b):
        self.groups = 78 - b.y.shape[1] // 256
        n = self.groups * 256
        self.tail = Rows(layer.gu, b, [(n, 19968), (19968 + n, 39936)], True)

    def __call__(self, layer, x):
        self.tail.start(x)
        out = x.new_empty((16, self.groups * 256))
        tmp = x.new_empty(26 * 4224)
        invoke(lib.tp_gate_prefix, layer.gu.w, layer.gu.mt, x, out, tmp, self.groups)
        return layer.down(torch.cat((out, self.tail.join()), dim=1))


class Attention:
    """Shard each Q, K, V and gate matrix, then shard O by output rows.

    In overlap mode only the final gate channels leave the owner. All
    Q/K/V are available before joining, so attention hides the transfer.
    """

    def __init__(self, layer, b, out):
        self.full = out is not None
        dev = b.dev
        n = b.y.shape[1]
        if self.full:
            h = (n - 256) // 2
            cuts = [(0, 4096, h), (4096, 4352, 128), (4352, 4608, 128), (4608, 8704, h)]
            local = [(a, z - m) for a, z, m in cuts]
            remote = [(z - m, z) for a, z, m in cuts]
            self.sizes = ([z - a for a, z in local], [z - a for a, z in remote])
            split = 6656 - out.y.shape[1]
            self.out = Rows(layer.out, out, [(split, 6656)])
            self.local_out = slice_rows(layer.out, dev, [(0, split)])
        else:
            local = [(0, 8704 - n)]
            remote = [(8704 - n, 8704)]
        self.peer = Rows(layer.qkvg, b, remote)
        self.local = slice_rows(layer.qkvg, dev, local)

    def project(self, x):
        self.peer.start(x)
        a = self.local(x)
        if self.full:
            l = a.split(self.sizes[0], 1)
            r = self.peer.join().split(self.sizes[1], 1)
            return torch.cat([v for pair in zip(l, r) for v in pair], dim=1)
        # treekv reads only the first 4,608 elements of each 8,704-wide row.
        z = x.new_empty((16, 8704))
        z[:, : a.shape[1]].copy_(a)
        return z

    def finish(self, layer, z, a):
        if self.full:
            x = gate(z, a)
            self.out.start(x)
            y = self.local_out(x)
            return torch.cat((y, self.out.join()), dim=1)
        tail = self.peer.join()
        z[:, -tail.shape[1] :].copy_(tail)
        return layer.out.attention(z, a)


def configure(stages, mode, groups, extra):
    for i, stage in enumerate(stages):
        dev, peer = stage.dev, stages[1 - i].dev
        with torch.cuda.device(dev):
            # A small GPU 0 share applies when GPU 1 owns the residual.
            # The second stage keeps the original FP32 sharded down sum.
            full = mode == "full"
            if i or groups == 20:
                ff = Bridge(dev, peer, extra if i else 0)
                work = Work
            elif full:
                ff = Exchange(dev, peer, 6656, 6656, groups)
                work = Partial
            else:
                ff = Exchange(dev, peer, 6656, groups * 256)
                work = Prefix
            if mode != "ffn":
                widths = (1024, 4352) if full else (512, 2048)
                proj = Exchange(dev, peer, 6656, widths[i])
                out = Exchange(dev, peer, 4096, 3328 if i else 1024) if full else None
            for block in stage.layers:
                block.parallel = work(block, ff)
                block.tp = None if mode == "ffn" else Attention(block, proj, out)
