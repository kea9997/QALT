"""Two independent DFlash lanes sharing a 16-row target pass on SM120."""

from copy import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .guards import NonFiniteLogits
from .nvfp4 import (
    _FINAL,
    _SELF,
    STOP,
    AnswerBudget,
    P,
    PhraseLoopGuard,
    RepeatTokenGuard,
    at,
    max_repeat_token_limit,
)
from .sm120 import Z, check


def slot_capacity(engine, free):
    """Size the secondary cache without touching the primary context."""
    fixed = (
        39 * engine.layers[0].cap * 1024
        + 5 * min(engine.draft.layers[0].cap, 4096) * 4096
    )
    available = free - fixed - (224 << 20)
    for capacity in (65536, 32768, 16384, 8192):
        if engine.ctx >= capacity and 13 * capacity * 288 <= available:
            return capacity
    return 0


@dataclass
class LaneRequest:
    ids: list
    limit: int
    concise: bool = False
    sampling: object = None
    tools: bool = False
    stop_when: object = None


class PairDecoder:
    def __init__(self, engine):
        a = engine
        if not (
            a.draft
            and a.draft.head
            and a.graphs
            and a.grouped
            and a.tree
            and a.residual_draft
        ):
            raise ValueError("Pair decode requires the grouped DFlash CUDA graph path")
        if getattr(a, "sparse_global", False):
            raise ValueError("Pair decode requires full global attention")
        g = a.g
        b = copy(a)
        b.slot = 1
        b.ctx = slot_capacity(a, g.free_memory())
        if not b.ctx:
            raise MemoryError("No room for a second KV slot")
        b.layers = [copy(l) for l in a.layers]
        for layer in b.layers:
            if not layer.local:
                layer.cap = b.ctx
            layer.kv = g.alloc(layer.cap * (1024 if layer.local else 288))
        b.kvptrs = g.put(np.array([layer.kv.value for layer in b.layers], np.uint64))
        b.start = g.alloc(b.inputs.nbytes)
        b.ids, b.layout = at(b.start, 4), at(b.start, 17 * 4)
        b.path = g.alloc(17 * 4)
        # The logits tile is shared. Config, history and status must survive
        # capture at distinct addresses, including pinned host transfers.
        b.sample_cfg_host = g.pinned(8, np.uint32)
        b.sample_recent_host = g.pinned(128, np.int32)
        b.sample_status_host = g.pinned(16, np.int32)
        b.sample_cfg = g.alloc(8 * 4)
        b.sample_recent = g.alloc(128 * 4)
        b.sample_status = g.alloc(16 * 4)
        b.draft = d = copy(a.draft)
        d.e = b
        d.layers = [copy(l) for l in a.draft.layers]
        for layer in d.layers:
            # Draft commits cover at most 2048 trailing tokens plus a 16-row tree.
            layer.cap = min(layer.cap, 4096)
            layer.cache = g.alloc(layer.cap * 4096)
        d.ids = g.pinned(17, np.int32)
        d.ids.fill(201818)
        d.packet = g.alloc(17 * 4)
        d.host_packet = g.pinned(17, np.int32)
        d.control = g.alloc(8)
        d.initial = g.pinned(2, np.int32)
        b.edit_cache = b.host_prefix = b.block_kv = None
        self.slots = (a, b)
        # The second attention reads the high eight rows of the joint QKV tile.
        view = copy(b)
        view.z = at(a.z, 8 * 8704 * 2)
        view.a = at(a.a, 8 * 4096 * 2)
        self.views = (a, view)

    def attention(self, i):
        for slot, e in enumerate(self.views):
            e.write_attention(
                e.layers[i], 8, e.layout, P(), bool(self.share_mask & (1 << slot))
            )

    def build(self):
        a, b = self.slots
        g = a.g
        for i, e in enumerate(self.slots):
            d = e.draft
            if self.sample_mask & (1 << i):
                g.upload(e.sample_cfg_host, e.sample_cfg)
                g.upload(e.sample_recent_host, e.sample_recent)
            g.upload(d.ids, e.start)
            d.forward(True, self.compact, fused_mlp=True)
            g.launch("proposal_tree", 1, 16, d.edges, e.ids, e.layout, d.control)
        check(g.d.cuMemcpyDtoDAsync_v2(at(a.ids, 32), b.ids, Z(32), g.stream))
        a.forward(16, 16, None, peer=self)
        for index, e in enumerate(self.slots):
            d = e.draft
            g.launch(
                "accept_narrow",
                1,
                16,
                e.ids,
                e.layout,
                at(a.next, index * 32),
                e.path,
                d.packet,
                d.control,
                8,
            )
            g.launch(
                "compact_path",
                52,
                256,
                e.kvptrs,
                P(),
                e.start,
                e.path,
                0,
                e.layers[0].cap,
                e.ctx,
            )
            d.commit(16, path=e.path, offset=index * 8)
            g.download(d.packet, d.host_packet)
            if self.sample_mask & (1 << index):
                g.download(e.sample_status, e.sample_status_host[:8])

    def batch(self, prompts, limits):
        """Run a finite FIFO, preserving submission order in the result."""
        if len(prompts) != len(limits) or len(prompts) < 2:
            raise ValueError("Expected at least two prompts with matching limits")
        if any(
            not ids
            or cap < 1
            or len(ids) + cap + 15 > self.slots[0 if i == 0 else 1].ctx
            for i, (ids, cap) in enumerate(zip(prompts, limits))
        ):
            raise ValueError("A prompt cannot fit in the available slots")
        indices = [0, 1]
        queue = iter(range(2, len(prompts)))
        result = [None] * len(prompts)

        def refill(i):
            n = next(queue, None)
            if n is not None:
                indices[i] = n
                return LaneRequest(prompts[n], limits[n])

        def finish(i, tokens, first, end):
            result[indices[i]] = tokens, first, end

        self.generate(prompts[:2], limits[:2], on_finish=finish, refill=refill)
        for error in self.errors:
            if error is not None:
                raise error
        if any(r is None for r in result):
            raise RuntimeError("Incomplete batch")
        return tuple(map(list, zip(*result)))

    def generate(
        self,
        prompts,
        limits,
        emit=None,
        concise=(False, False),
        *,
        sampling=(None, None),
        tools=(False, False),
        stop_when=(None, None),
        on_finish=None,
        refill=None,
        reuse_primary=False,
    ):
        """Two physical KV slots. Refill only after all GPU results were consumed."""
        if any(
            len(v) != 2 for v in (prompts, limits, concise, sampling, tools, stop_when)
        ):
            raise ValueError("Expected options for both slots")

        def validate(i, req):
            if (
                not req.ids
                or req.limit < 1
                or len(req.ids) + req.limit + 15 > self.slots[i].ctx
            ):
                raise ValueError("Insufficient context for paired verification")
            if req.sampling is not None and not 1 <= req.sampling.top_k <= 256:
                raise ValueError("Pair sampler needs top_k from 1 to 256")

        initial = [
            LaneRequest(*args)
            for args in zip(prompts, limits, concise, sampling, tools, stop_when)
        ]
        solo = prompts[1] is None and refill is not None
        if solo:
            initial.pop()
        for i, req in enumerate(initial):
            validate(i, req)
        if sampling[0] is not None and sampling[0] is sampling[1]:
            raise ValueError("Each slot needs an independent sampler")
        prompts, limits, sampling, stop_when = map(
            list, (prompts, limits, sampling, stop_when)
        )
        self.sample_mask = 0
        self.errors = [None, None]
        self.widths = [None, None]
        self.steps, self.proposed, self.accepted = [0, 0], [0, 0], [0, 0]
        self.prefill = [0.0, 0.0]
        self.paired = [False, False]
        self.chunk_yields = [0, 0]
        self.ordinals = [0, 0]
        self.cached = [0, 0]
        self.admissions = 0
        self.starts = [0.0, 0.0]
        out = [[], []]
        first, end = [None, None], [None, None]
        if solo:
            end[1] = 0.0
        guards, budgets = [None, None], [None, None]
        excluded = self.slots[0].draft.excluded
        compact = [False, False]
        self.compact = False
        start = perf_counter()

        def update(i, tokens, width=0):
            budget = budgets[i]
            before = len(out[i])
            if width:
                self.widths[i][width] += 1
                self.steps[i] += 1
                self.proposed[i] += width - 1
                if budget and not budget.done:
                    tokens = budget.clip(out[i], tokens)
            for token in tokens:
                if compact[i] and token in excluded:
                    compact[i] = self.compact = False
                out[i].append(token)
                for guard in guards[i]:
                    guard.observe(token)
                if token in STOP or len(out[i]) >= limits[i]:
                    end[i] = perf_counter() - start
                    break
                if any(guard.tripped for guard in guards[i]):
                    if (
                        budget
                        and not budget.done
                        and tuple(out[i][:3]) == _SELF
                        and 200007 not in out[i]
                    ):
                        budget.done = budget.pending = True
                        for guard in guards[i]:
                            guard.reset()
                    else:
                        end[i] = perf_counter() - start
                    break
            if width:
                self.accepted[i] += len(out[i]) - before - 1
            if emit:
                emit(i, out[i])
            if end[i] is None and stop_when[i] is not None and stop_when[i](out[i]):
                # A guard may require an independent recovery pass.
                end[i] = perf_counter() - start
            elif end[i] is not None and on_finish:
                on_finish(i, out[i], first[i], end[i])

        def reject(i, exc):
            self.errors[i] = exc
            end[i] = perf_counter() - start

        def fallback(i, row):
            lane = self.slots[i]
            token = lane.sample_row(sampling[i], row, out[i][-128:])
            remaining = limits[i] - len(out[i]) - 1
            if remaining and token not in STOP:
                lane.draft.begin_tree(remaining)
            return [token]

        def advance(i):
            # A full-width decode fits between two prompt chunks. No replay
            # may nest inside graph capture or an unconsumed paired packet.
            e = self.slots[i]
            pos = len(prompts[i]) + len(out[i]) - 1
            try:
                tokens = e.draft.verify_tree(
                    pos,
                    out[i][-1],
                    options=e.decode_options,
                    compact=compact[i],
                    sampling=sampling[i],
                    recent=out[i][-128:],
                )
                if tokens is None:
                    tokens = fallback(i, 0)
            except NonFiniteLogits as exc:
                reject(i, exc)
                return
            update(i, tokens, 16)

        def replace(i):
            if refill is None or self.errors[i] is not None:
                return
            request = refill(i)
            if request is not None:
                validate(i, request)
                if request.sampling is not None and request.sampling is sampling[1 - i]:
                    raise ValueError("Each slot needs an independent sampler")
                admit(i, request, False)

        def admit(i, req, original):
            e = self.slots[i]
            ids, limit = req.ids, req.limit
            prompts[i], limits[i], sampling[i], stop_when[i] = (
                ids,
                limit,
                req.sampling,
                req.stop_when,
            )
            self.starts[i] = 0.0 if original else perf_counter() - start
            self.admissions += 1
            self.ordinals[i] = self.admissions
            self.steps[i] = self.proposed[i] = self.accepted[i] = self.chunk_yields[
                i
            ] = 0
            self.widths[i] = {8: 0, 12: 0, 16: 0}
            self.paired[i] = False
            self.errors[i] = first[i] = end[i] = None
            self.prefill[i] = 0.0
            out[i] = []
            guards[i] = RepeatTokenGuard(max_repeat_token_limit()), PhraseLoopGuard()
            budgets[i] = (
                AnswerBudget(limit, False, req.concise)
                if e.answer_budget
                and not req.tools
                and limit >= 32
                and tuple(ids[-3:]) == (200008, 200022, 140680)
                else None
            )
            compact[i] = bool(excluded and excluded.isdisjoint(ids))
            peer = 1 - i
            paused = 0.0

            def tick():
                nonlocal paused
                before = perf_counter()
                if end[peer] is not None:
                    replace(peer)
                if (
                    first[peer] is not None
                    and end[peer] is None
                    and not (budgets[peer] and budgets[peer].pending)
                ):
                    advance(peer)
                    self.chunk_yields[i] += 1
                paused += perf_counter() - before

            opts = {}
            if len(ids) > getattr(e, "chunk", 4608):
                opts["on_chunk"] = tick
            try:
                tokens, stats = e.generate(
                    ids,
                    1,
                    reuse=(reuse_primary and i == 0 and original),
                    sampling=sampling[i],
                    tools=req.tools,
                    **opts,
                )
            except NonFiniteLogits as exc:
                reject(i, exc)
                return
            self.cached[i] = stats.get("cached", 0)
            self.prefill[i] = max(0.0, stats["prefill_s"] - paused)
            first[i] = perf_counter() - start
            update(i, tokens)
            if end[i] is None:
                e.draft.begin_tree(limit - 1)

        order = list(range(len(initial)))
        if len(order) == 2 and len(prompts[0]) > max(1024, 2 * len(prompts[1])):
            order.reverse()
        for i in order:
            admit(i, initial[i], True)
        g = self.slots[0].g
        while True:
            previous = self.admissions
            for i in range(2):
                if end[i] is not None:
                    replace(i)
            if all(t is not None for t in end):
                if previous == self.admissions:
                    break
                continue
            for i, budget in enumerate(budgets):
                if not budget or not budget.pending or end[i] is not None:
                    continue
                e = self.slots[i]
                pos = len(prompts[i]) + len(out[i]) - 1
                batch = [out[i][-1], *_FINAL]
                pred = e.run(batch, pos, 1)[0]
                if sampling[i] is not None and pred not in STOP:
                    try:
                        pred = e.sample_row(sampling[i], 0, out[i][-128:])
                    except NonFiniteLogits as exc:
                        reject(i, exc)
                        continue
                e.draft.commit(len(batch))
                budgets[i] = None
                update(i, [*_FINAL, pred])
                e.draft.begin_tree(limits[i] - len(out[i]))
            active = [i for i in range(2) if end[i] is None]
            if len(active) < 2:
                if active:
                    advance(active[0])
                continue
            self.paired[0] = self.paired[1] = True
            self.compact = all(compact)
            self.sample_mask = int(sampling[0] is not None) + 2 * int(
                sampling[1] is not None
            )
            self.share_mask = 0
            for i in active:
                d = self.slots[i].draft
                pos = len(prompts[i]) + len(out[i]) - 1
                if pos >= 4096 and getattr(
                    self.slots[i].decode_options, "shared_kv", False
                ):
                    self.share_mask |= 1 << i
                d.ids[0], d.ids[1] = pos, out[i][-1]
                if sampling[i] is not None:
                    self.slots[i].prepare_sampling(sampling[i], out[i][-128:], pos)
            g.replay(
                ("pair", self.compact, self.sample_mask, self.share_mask), self.build
            )
            g.sync()
            for i, e in enumerate(self.slots):
                if sampling[i] is not None:
                    status = e.sample_status_host[:8]
                    if 1 in status:
                        reject(
                            i, NonFiniteLogits("GPU sampler detected non-finite logits")
                        )
                        continue
                    if 2 in status:
                        try:
                            update(i, fallback(i, 8 * i), 8)
                        except NonFiniteLogits as exc:
                            reject(i, exc)
                        continue
                packet = e.draft.host_packet
                count = int(packet[0])
                if not 1 <= count <= 8:
                    raise RuntimeError("Invalid paired token count")
                update(i, packet[1 : count + 1].tolist(), 8)
        g.sync()
        if reuse_primary:
            # The shared target scratch is transient. Only publish the primary
            # lane's committed prefix, with a conservative ring overwrite bound.
            lane = self.slots[0]
            if self.errors[0] is not None:
                lane._clear_active()
            elif out[0]:
                lane.previous = tuple(prompts[0]) + tuple(out[0][:-1])
                lane.previous_draft = lane.draft
                lane.written = min(lane.ctx, len(lane.previous) + 16)
                lane.draft_floor = max(lane.draft_floor, len(prompts[0]) - 2048)
        return out, first, end
