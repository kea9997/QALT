"""Parallel greedy vocabulary selection. Transfer one hidden block and local winners only."""

import copy

import torch

from .ops import I, P, invoke, lib

lib.rank_one.argtypes = [P, P, P, I, I, P]
lib.rank16.argtypes = [P] * 4 + [I, P]


class Vocab:
    def __init__(self, owner, peer, k, rows):
        if (
            (k, rows) not in ((16, 15), (1, 16))
            or owner.w.device == peer.w.device
            or any((q.n, q.k, q.bits) != (202048, 6656, 16) for q in (owner, peer))
        ):
            raise ValueError("Expected two identical Glimmer INT4 head layouts")
        self.owner = owner
        self.k = k
        self.local = copy.copy(owner)
        self.other = copy.copy(peer)
        self.dev = owner.w.device
        self.peer = peer.w.device
        self.mid = 110592 if k == 16 else 102400
        for q, start, end in (
            (self.local, 0, self.mid),
            (self.other, self.mid, owner.n),
        ):
            q.n = end - start
            q.w = q.w[start:end]
            q.mt = q.mt[start // 16 : end // 16]
        self.x = torch.empty((rows, 6656), device=self.peer, dtype=torch.half)
        self.y = self.x.new_empty((rows, self.other.n))
        self.tmp = self.x.new_empty(26 * 4224)
        if k == 1:
            self.work = self.x.new_empty(
                (rows, (self.other.n + 2047) // 2048), dtype=torch.long
            )
        else:
            self.score = self.x.new_empty((rows, 16))
            self.work = self.x.new_empty((rows, 23, 16), dtype=torch.int32)
            self.ids = self.x.new_empty((rows, 16), dtype=torch.long)
        self.remote = self.x.new_empty((2, rows, k), dtype=torch.float32)
        self.rt = torch.cuda.Stream(device=self.peer)
        self.tx = torch.cuda.Stream(device=self.dev)
        self.send = torch.empty((rows, 6656), dtype=torch.half, pin_memory=True)
        self.recv = torch.empty((2, rows, k), dtype=torch.float, pin_memory=True)
        self.gate = torch.cuda.Event()
        self.ready = torch.cuda.Event()
        self.done = torch.cuda.Event()

    def pick(self, q, x):
        s = q(x)
        if self.k == 1:
            return s.max(dim=1, keepdim=True)
        return s.topk(self.k, dim=1)

    def __call__(self, x):
        if x.shape != self.x.shape or x.dtype != torch.half or x.device != self.dev:
            raise ValueError("Invalid split vocabulary input")
        st = torch.cuda.current_stream(self.dev)
        self.gate.record(st)
        with torch.cuda.stream(self.tx):
            self.tx.wait_event(self.gate)
            self.send.copy_(x, non_blocking=True)
            self.ready.record(self.tx)
        with torch.cuda.stream(self.rt):
            self.rt.wait_event(self.ready)
            self.x.copy_(self.send, non_blocking=True)
            o = self.other
            invoke(
                lib.plane4,
                o.w,
                o.mt,
                self.x,
                self.y,
                self.tmp,
                o.n,
                6656,
                len(self.x),
                0,
                16,
            )
            if self.k == 1:
                invoke(lib.rank_one, self.y, self.work, self.remote, len(self.x), o.n)
            else:
                invoke(lib.rank16, self.y, self.work, self.score, self.ids, len(self.x))
                self.remote[0].copy_(self.score)
                self.remote[1].copy_(self.ids)
            self.recv.copy_(self.remote, non_blocking=True)
            self.done.record(self.rt)
        scores, ids = self.pick(self.local, x)
        st.wait_event(self.done)
        values = self.recv.to(self.dev, non_blocking=True)
        peer_ids = values[1].long() + self.mid
        if self.k == 1:
            return torch.where(
                values[0, :, :1] > scores, peer_ids[:, :1], ids
            ).flatten()
        logits = torch.cat((scores, values[0].half()), dim=1)
        choices = torch.cat((ids, peer_ids), dim=1)
        scores, idx = logits.topk(self.k, dim=1)
        return scores, choices.gather(1, idx)
