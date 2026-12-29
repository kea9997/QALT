"""Dynamic DFlash lanes sharing a 16-row target pass on SM120."""

import ctypes as C
from copy import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .guards import NonFiniteLogits
from .nvfp4 import (
    _FINAL,
    _SELF,
    DECODE_SPLITS,
    STOP,
    AnswerBudget,
    P,
    PhraseLoopGuard,
    RepeatTokenGuard,
    at,
    max_repeat_token_limit,
)
from .nvfp4_chat import prepare_chat
from .nvfp4_draft import EditSpan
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
    session: str = ""


def decode_group(active, limits, ordinals, steps, *, throughput=False):
    """Give two short jobs a bounded head start on a newly filled queue.

    Every lane already has its first token. Keep physical order for the
    packed ID buffer. In particular, a participating lane zero owns row zero.
    Never wait for another arrival and never pause a lane beyond four steps.
    """
    if len(active) == 4 and min(limits[i] for i in active) >= 32:
        shortest = min(limits[i] for i in active)
        longest = max(limits[i] for i in active)
        # A full greedy queue can fill the 16-row tile after one head-start.
        # Keep the longer latency preference on tools, sampling and source edits.
        burst = 1 if throughput else (4 if shortest * 2 <= longest else 3)
        if max(steps[i] for i in active) < burst:
            ranked = sorted(active, key=lambda i: (limits[i], ordinals[i]))
            active = sorted(ranked[:2])
    if len(active) == 3:
        # One lane can use a wider proposal. Choose by requested budget,
        # keeping the layout stable until the next admission or completion.
        lead = min(active, key=lambda i: (limits[i], ordinals[i]))
        return active, tuple(8 if i == lead else 4 for i in active)
    return active, (8, 8) if len(active) == 2 else (4, 4, 4, 4)


class DecodeLanes(C.Structure):
    """CUDA graph parameter for four consecutive groups of four target rows."""

    _fields_ = [
        ("kv", P * 4),
        ("start", P * 4),
        ("cap", C.c_int * 4),
        ("base", C.c_int * 4),
    ]

    @classmethod
    def for_layer(cls, views, index):
        lanes = cls()
        row = 0
        for view, width, _ in views:
            if width not in (4, 8):
                raise ValueError("Expected complete four-row groups")
            layer = view.layers[index]
            for k in range(row // 4, (row + width) // 4):
                lanes.kv[k] = layer.kv
                lanes.start[k] = view.start
                lanes.cap[k] = layer.cap
                lanes.base[k] = row
            row += width
        if row != 16:
            raise ValueError("Expected 16 target rows")
        return lanes


class DraftLanes(C.Structure):
    """Four descriptors per tile. An eight-row lane occupies two groups."""

    _fields_ = [
        ("kv", P * 4),
        ("start", P * 4),
        ("count", P * 4),
        ("cap", C.c_int * 4),
        ("base", C.c_int * 4),
        ("width", C.c_int * 4),
    ]

    @classmethod
    def for_layer(cls, views, index):
        lanes = cls()
        base = 0
        for view, width, _ in views:
            layer = view.draft.layers[index]
            for k in range(base // 4, (base + width) // 4):
                lanes.kv[k] = layer.cache
                lanes.start[k] = view.start
                lanes.count[k] = at(view.path, 16 * 4)
                lanes.cap[k] = layer.cap
                lanes.base[k] = base
                lanes.width[k] = width
            base += width
        if base != 16:
            raise ValueError("Expected 16 draft rows")
        return lanes


class PairDecoder:
    def __init__(self, engine, max_slots=2):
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
        if max_slots not in (2, 3, 4):
            raise ValueError("NVFP4 supports two to four running slots")
        self.max_slots = max_slots if a.paged_kv is not None else 2
        self.slots = (a,)
        self.accept_path = a.g.alloc(17 * 4)
        self.peak_slots = 0
        self.active_slots = 0
        if not self.grow(1):
            raise MemoryError("No room for a second KV slot")

    def grow(self, index):
        """Keep captured pointers for the engine lifetime. Add rings only on demand."""
        if index < len(self.slots):
            return True
        if index != len(self.slots) or index >= self.max_slots:
            return False
        a = self.slots[0]
        g = a.g
        free = g.free_memory()
        b = copy(a)
        b.slot = index
        b.ctx = slot_capacity(a, free)
        if not b.ctx:
            return False
        b.rings = None
        if a.paged_kv is not None:
            fixed = (
                39 * a.layers[0].cap * 1024
                + 5 * min(a.draft.layers[0].cap, 4096) * 4096
            )
            if free < fixed + (224 << 20):
                return False
            b.paged_kv = g.reserve_kv(b.ctx)
            b.rings = g.reserve_rings(fixed)

        used = 0

        def ring(size):
            nonlocal used
            if b.rings is None:
                return g.alloc(size)
            start = at(b.rings.ptr, used)
            used += size
            if used > b.rings.bytes_for():
                raise ValueError("Secondary ring allocation exceeds reservation")
            return start

        b.layers = [copy(l) for l in a.layers]
        for i, layer in enumerate(b.layers):
            if not layer.local:
                layer.cap = b.ctx
            if layer.local:
                layer.kv = ring(layer.cap * 1024)
            else:
                layer.kv = (
                    b.paged_kv.ptrs[i // 4]
                    if b.paged_kv is not None
                    else g.alloc(layer.cap * 288)
                )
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
            layer.cache = ring(layer.cap * 4096)
        d.ids = g.pinned(17, np.int32)
        d.ids.fill(201818)
        d.packet, d.host_packet = g.packet(index)
        d.control = g.alloc(8)
        d.initial = g.pinned(2, np.int32)
        b.edit_cache = b.host_prefix = b.block_kv = b.pair_decoder = None
        b.clear_prefix()
        self.slots += (b,)
        return True

    def reclaim(self, tokens):
        """Before a new primary request, return *idle* secondary pages as needed."""
        a = self.slots[0]
        if a.paged_kv is None or tokens <= a.paged_kv.capacity:
            return
        minimum = a.paged_kv.bytes_for(tokens) - a.paged_kv.mapped_bytes + (160 << 20)
        if minimum <= a.g.free_memory():
            return
        for b in reversed(self.slots[1:]):
            b.paged_kv.ensure(0, shrink=True)
            b.rings.trim()
            if hasattr(b, "_clear_active"):
                b._clear_active()
            if a.g.free_memory() >= minimum:
                break

    def reserve_lane(self, index, tokens):
        lane = self.slots[index]
        if tokens > lane.ctx:
            return False
        if getattr(self.slots[1], "rings", None) is None:
            return True
        pages = lane.paged_kv
        rings = getattr(lane, "rings", None)
        needed = max(0, pages.bytes_for(tokens) - pages.mapped_bytes)
        if rings:
            needed += rings.bytes_for() - rings.mapped_bytes
        if needed and lane.g.free_memory() < needed + (128 << 20):
            return False
        # Check the entire generation allowance before dequeuing. Already
        # active lanes must never have to race a newcomer for the final page.
        try:
            if rings:
                rings.map()
            pages.ensure(tokens, shrink=index != 0 and pages.capacity > tokens + 16384)
            if len(getattr(lane, "previous", ())) > pages.capacity:
                lane._clear_active()
        except MemoryError:
            if rings:
                rings.trim()
                lane._clear_active()
            return False
        return True

    def reserve_batch(self, lengths):
        if getattr(self.slots[1], "rings", None) is None:
            return True
        self.reclaim(lengths[0])
        idle = list(self.slots[len(lengths) :])
        for i, n in enumerate(lengths):
            if not n:
                continue
            if n > self.slots[i].ctx:
                return False
            # A short primary can be followed by a *longer second* prompt.
            # Before admission only, evict idle tail slots until both fit.
            while not self.reserve_lane(i, n):
                if not idle:
                    return False
                peer = idle.pop()
                peer.paged_kv.ensure(0, shrink=True)
                peer.rings.trim()
                if hasattr(peer, "_clear_active"):
                    peer._clear_active()
        return True

    def attention(self, i):
        # A single packed tile has space for all sixteen independent rows.
        # The graph captures the descriptor by value, with no host upload
        # on replay. The lane starts and tree layouts stay on the device.
        a = self.slots[0]
        local = a.layers[i].local
        shared = not local and bool(self.share_mask)
        lanes = DecodeLanes.for_layer(self.views, i)
        launch = a.g.launch
        launch("writekv_lanes", 16 * 9, 128, a.z, a.q, local, a.trig, lanes)
        launch(
            "lanes_local" if local else "lanes_shared" if shared else "lanes_global",
            (2, 4, DECODE_SPLITS) if shared else (2, 16, DECODE_SPLITS // 4),
            128,
            a.q,
            a.attn,
            DECODE_SPLITS,
            lanes,
        )
        launch("merge16", 32 * 16, 128, a.attn, a.z, a.a, DECODE_SPLITS, P())

    def draft_attention(self, layer):
        """Each DFlash proposal sees just its own anchor, masks and history."""
        a = self.slots[0]
        lanes = DraftLanes.for_layer(self.views, layer)
        weights = a.draft.layers[layer]
        launch = a.g.launch
        launch(
            "draftkv_lanes",
            (40, 16, 1),
            64,
            a.z,
            a.q,
            weights.qn,
            weights.kn,
            a.trig,
            lanes,
        )
        launch("draft16_lanes", (32, 4, 4), 128, a.q, a.attn, lanes)
        launch("merge16", 32 * 16, 128, a.attn, P(), a.a, 16, P())

    def pack_ids(self):
        a = self.slots[0]
        for i, offset, width in self.layout:
            if i != 0:
                check(
                    a.g.d.cuMemcpyDtoDAsync_v2(
                        at(a.ids, offset * 4),
                        self.slots[i].ids,
                        Z(width * 4),
                        a.g.stream,
                    )
                )

    def build(self):
        a = self.slots[0]
        g = a.g
        self.views = []
        g.mark(0)
        for i, offset, width in self.layout:
            e = self.slots[i]
            view = copy(e)
            view.z = at(a.z, offset * 8704 * 2)
            view.a = at(a.a, offset * 4096 * 2)
            view.q = at(a.q, offset * 4096 * 2)
            self.views.append((view, width, bool(self.share_mask & (1 << i))))
            d = e.draft
            if self.sample_mask & (1 << i):
                g.upload(e.sample_cfg_host, e.sample_cfg)
                g.upload(e.sample_recent_host, e.sample_recent)
            g.upload(d.ids, e.start)
        self.pack_ids()
        a.draft.hidden_rows(fused_mlp=True, batch=self)
        a.draft.project_head(a.x, True, self.compact)
        for view, _, _ in self.views:
            view.q = a.q
        for i, offset, width in self.layout:
            e = self.slots[i]
            d = e.draft
            d.select_tree(offset, width, self.compact)
            g.launch(
                "proposal_narrow", 1, 16, d.edges, e.ids, e.layout, d.control, width
            )
        self.pack_ids()
        g.mark(1)
        a.forward(16, 16, None, peer=self)
        g.mark(2)
        for index, offset, width in self.layout:
            e = self.slots[index]
            d = e.draft
            g.launch(
                "accept_pack",
                1,
                16,
                e.ids,
                e.layout,
                at(a.next, offset * 4),
                e.path,
                d.packet,
                d.control,
                width,
                self.accept_path,
                offset,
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

        # Project all accepted tap rows together. The per-slot count and
        # position stay on device, including on a 4 -> 3 -> 2 transition.
        a.draft.fc(a.taps, a.y, 16, path=self.accept_path)
        g.launch("rmsdraft", 16, 256, a.y, a.draft.hidden, a.x, 0)
        for layer, weights in enumerate(a.draft.layers):
            weights.kv(a.x, a.z, 16)
            lanes = DraftLanes.for_layer(self.views, layer)
            g.launch("commit_lanes", (8, 16, 1), 64, a.z, weights.kn, a.trig, lanes)
        g.mark(3)
        for index, offset, width in self.layout:
            e = self.slots[index]
            if self.sample_mask & (1 << index):
                g.download(e.sample_status, e.sample_status_host[:width])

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
        needs = [len(ids) + limit + 15 for ids, limit in zip(prompts, limits)]
        indices = list(range(getattr(self, "max_slots", 2)))
        cursor = 2
        result = [None] * len(prompts)
        declined = set()

        def refill(i):
            nonlocal cursor
            if cursor >= len(prompts) or i in declined:
                return
            if (i >= len(self.slots) and not self.grow(i)) or not self.reserve_lane(
                i, needs[cursor]
            ):
                declined.add(i)
                return
            indices[i] = cursor
            cursor += 1
            declined.clear()
            return LaneRequest(prompts[cursor - 1], limits[cursor - 1])

        def finish(i, tokens, first, end):
            result[indices[i]] = tokens, first, end

        self.generate(prompts[:2], limits[:2], on_finish=finish, refill=refill)
        if cursor != len(prompts):
            raise MemoryError("No slot can admit the queued prompt")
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
        sessions=("", ""),
        initial_slots=None,
    ):
        """Start up to two lanes and admit more only between complete GPU steps."""
        if any(
            len(v) != 2
            for v in (prompts, limits, concise, sampling, tools, stop_when, sessions)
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
            for args in zip(
                prompts, limits, concise, sampling, tools, stop_when, sessions
            )
        ]
        solo = prompts[1] is None and refill is not None
        if solo:
            initial.pop()
        indices = (
            tuple(range(len(initial)))
            if initial_slots is None
            else tuple(initial_slots)
        )
        if (
            len(indices) != len(initial)
            or len(set(indices)) != len(indices)
            or any(i < 0 or i >= len(self.slots) for i in indices)
        ):
            raise ValueError("Invalid initial slot assignment")
        initial = dict(zip(indices, initial))
        lengths = [0] * (max(indices) + 1)
        for i, req in initial.items():
            validate(i, req)
            lengths[i] = len(req.ids) + req.limit + 15
        if sampling[0] is not None and sampling[0] is sampling[1]:
            raise ValueError("Each slot needs an independent sampler")
        if not self.reserve_batch(lengths):
            raise MemoryError("Insufficient memory for the initial requests")
        nslots = getattr(self, "max_slots", 2)
        prompts, limits, sampling, stop_when = ([None] * nslots for _ in range(4))
        self.sample_mask = 0
        self.errors = [None] * nslots
        self.widths = [None] * nslots
        self.steps, self.proposed, self.accepted = ([0] * nslots for _ in range(3))
        self.prefill = [0.0] * nslots
        self.paired = [False] * nslots
        self.chunk_yields = [0] * nslots
        self.ordinals = [0] * nslots
        self.cached = [0] * nslots
        self.admissions = 0
        self.peak_slots = 0
        self.active_slots = 0
        self.batch_width = [1] * nslots
        self.starts = [0.0] * nslots
        out = [[] for _ in range(nslots)]
        first = [None] * nslots
        end = [None if i in initial else 0.0 for i in range(nslots)]
        guards, budgets = [None] * nslots, [None] * nslots
        excluded = self.slots[0].draft.excluded
        compact = [False] * nslots
        publish = [False] * nslots
        quick = [False] * nslots
        edits = [None] * nslots
        self.edit_steps = [0] * nslots
        self.live_lanes = [None] * nslots

        def back(i, pos):
            arena = getattr(self.slots[i], "paged_kv", None)
            if arena is not None and pos + 16 > arena.capacity:
                arena.ensure(pos + 16)

        self.compact = False
        start = perf_counter()

        def save_lane(i):
            # A prefill with limit=1 recorded only the prompt. Publish the
            # committed decode path before a refill can switch sessions.
            if not publish[i]:
                return
            lane = self.slots[i]
            if self.errors[i] is not None or not out[i]:
                lane._clear_active()
                return
            lane.previous = tuple(prompts[i]) + tuple(out[i][:-1])
            lane.previous_draft = lane.draft
            lane.written = min(lane.ctx, len(lane.previous) + 16)
            lane.draft_floor = max(lane.draft_floor, len(prompts[i]) - 2048)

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
            self.live_lanes[i] = (
                len(prompts[i]),
                len(out[i]),
                self.edit_steps[i],
                self.cached[i],
                start + first[i],
                self.proposed[i],
                self.accepted[i],
            )
            if emit:
                emit(i, out[i])
            if end[i] is None and stop_when[i] is not None and stop_when[i](out[i]):
                # A guard may require an independent recovery pass.
                end[i] = perf_counter() - start
                if publish[i]:
                    self.slots[i]._clear_active()
            elif end[i] is not None:
                save_lane(i)
                if on_finish:
                    on_finish(i, out[i], first[i], end[i])

            if end[i] is not None:
                self.live_lanes[i] = None

        def reject(i, exc):
            self.live_lanes[i] = None
            self.errors[i] = exc
            if publish[i]:
                self.slots[i]._clear_active()
            end[i] = perf_counter() - start

        def fallback(i, row):
            lane = self.slots[i]
            token = lane.sample_row(sampling[i], row, out[i][-128:])
            remaining = limits[i] - len(out[i]) - 1
            if remaining and token not in STOP:
                lane.draft.begin_tree(remaining)
            return [token]

        def advance(i, candidate=None):
            # A full-width decode fits between two prompt chunks. No replay
            # may nest inside graph capture or an unconsumed paired packet.
            e = self.slots[i]
            pos = len(prompts[i]) + len(out[i]) - 1
            back(i, pos)
            try:
                if candidate is not None:
                    self.edit_steps[i] += 1
                tokens = e.draft.verify_tree(
                    pos,
                    out[i][-1],
                    candidate=candidate,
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
                if request.sampling is not None and any(
                    request.sampling is sampler
                    for j, sampler in enumerate(sampling)
                    if j != i
                ):
                    raise ValueError("Each slot needs an independent sampler")
                if not self.reserve_lane(i, len(request.ids) + request.limit + 15):
                    raise MemoryError("Insufficient memory for batch refill")
                admit(i, request, False)

        tool_lanes = [False] * nslots

        def admit(i, req, original):
            e = self.slots[i]
            ids, limit = req.ids, req.limit
            if hasattr(e, "select_session"):
                e.select_session(req.session)
            publish[i] = bool(req.session) or (reuse_primary and i == 0 and original)
            if publish[i] and hasattr(e, "previous"):
                # Apply the chat prefix policy only to this lane, after binding it.
                prepare_chat(e, ids)
            tool_lanes[i] = bool(req.tools)
            quick[i] = tool_lanes[i] or limit <= 64
            self.edit_steps[i] = 0
            self.live_lanes[i] = (len(ids), 0, 0, None, None)
            edits[i] = (
                EditSpan.for_request(ids, limit)
                if getattr(e, "prompt_lookup", False)
                and req.sampling is None
                and not req.tools
                else None
            )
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
            self.widths[i] = {4: 0, 8: 0, 12: 0, 16: 0}
            self.paired[i] = False
            self.batch_width[i] = 1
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
            paused = 0.0

            chunk = getattr(e, "chunk", 4608)
            prefill_tokens = len(ids)
            if publish[i] and hasattr(e, "prefix_length"):
                prefill_tokens -= e.prefix_length(ids)

            def service_peers(steps, *, boundary=False):
                # Bound the time between prefill launches. Grant extra
                # verification only to short tails and tool requests.
                nonlocal paused
                before = perf_counter()
                left = steps
                peers = [
                    j
                    for j in range(nslots)
                    if j != i and first[j] is not None and end[j] is None
                ]
                peers.sort(key=lambda j: (not quick[j], limits[j] - len(out[j])))
                for peer in peers:
                    extra = 0
                    remaining = limits[peer] - len(out[peer])
                    if quick[peer] or remaining <= 64:
                        extra = min(left, 16 if remaining <= 64 else 2)
                        left -= extra
                    for _ in range(extra + int(boundary)):
                        if end[peer] is not None or (
                            budgets[peer] and budgets[peer].pending
                        ):
                            break
                        advance(peer)
                        self.chunk_yields[i] += 1
                if boundary:
                    paused += perf_counter() - before

            def tick():
                nonlocal paused
                before = perf_counter()
                if original and i < 2 and end[1 - i] is not None:
                    replace(1 - i)
                paused += perf_counter() - before
                service_peers(6 if prefill_tokens > 2 * chunk else 0, boundary=True)

            opts = {}
            if len(ids) > chunk:
                opts["on_chunk"] = tick
            # The prefill MMA shape is unchanged. Adapt the decode work
            # between chunks, preserving the numerical path of long prompts.
            if prefill_tokens > 2 * chunk:
                service_peers(16)
            e.batch_reserve = len(ids) + limit + 15
            try:
                tokens, stats = e.generate(
                    ids,
                    1,
                    reuse=publish[i],
                    sampling=sampling[i],
                    tools=req.tools,
                    **opts,
                )
            except NonFiniteLogits as exc:
                reject(i, exc)
                return
            finally:
                e.batch_reserve = 0
            self.cached[i] = stats.get("cached", 0)
            self.prefill[i] = max(0.0, stats["prefill_s"] - paused)
            first[i] = perf_counter() - start
            update(i, tokens)
            if end[i] is None:
                e.draft.begin_tree(limit - 1)

        order = list(indices)
        if len(order) == 2 and len(initial[order[0]].ids) > max(
            1024, 2 * len(initial[order[1]].ids)
        ):
            order.reverse()
        for i in order:
            admit(i, initial[i], True)
        g = self.slots[0].g
        while True:
            previous = self.admissions
            for i in range(nslots):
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
                back(i, pos)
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
            active = [i for i in range(nslots) if end[i] is None]
            self.active_slots = len(active)
            self.peak_slots = max(self.peak_slots, len(active))
            # Give each matching lane one full-width target pass per round.
            # Keep unmatched lanes in their usual packed group, without
            # draining an entire file ahead of a concurrent short request.
            if any(edits):
                rest = []
                for i in active:
                    candidate = edits[i].propose(out[i]) if edits[i] else None
                    if candidate is None:
                        rest.append(i)
                    else:
                        advance(i, candidate)
                active = rest
            if len(active) < 2:
                if active:
                    advance(active[0])
                continue
            active, widths = decode_group(
                active,
                limits,
                self.ordinals,
                self.steps,
                throughput=len(active) == 4
                and not any(edits)
                and not any(tool_lanes)
                and not any(sampling),
            )
            self.compact = all(compact[i] for i in active)
            self.sample_mask = sum(1 << i for i in active if sampling[i] is not None)
            self.layout = []
            offset = 0
            for i, width in zip(active, widths):
                self.layout.append((i, offset, width))
                offset += width
                self.paired[i] = True
                self.batch_width[i] = max(self.batch_width[i], len(active))
            self.share_mask = 0
            for i in active:
                d = self.slots[i].draft
                pos = len(prompts[i]) + len(out[i]) - 1
                back(i, pos)
                if pos >= 4096 and getattr(
                    self.slots[i].decode_options, "shared_kv", False
                ):
                    self.share_mask |= 1 << i
                d.ids[0], d.ids[1] = pos, out[i][-1]
                if sampling[i] is not None:
                    self.slots[i].prepare_sampling(sampling[i], out[i][-128:], pos)
            key = ("pair", self.compact, self.sample_mask, self.share_mask)
            if active != [0, 1]:
                key += (tuple(active),)
            # Only a three-lane group has multiple layouts for the same
            # physical slots. Each wide lane needs its own captured graph.
            if len(active) == 3:
                key += (widths,)
            g.replay(key, self.build)
            g.sync()
            g.publish_phase("batch")
            for i, offset, width in self.layout:
                e = self.slots[i]
                if sampling[i] is not None:
                    status = e.sample_status_host[:width]
                    if 1 in status:
                        reject(
                            i, NonFiniteLogits("GPU sampler detected non-finite logits")
                        )
                        continue
                    if 2 in status:
                        try:
                            update(i, fallback(i, offset), width)
                        except NonFiniteLogits as exc:
                            reject(i, exc)
                        continue
                packet = e.draft.host_packet
                count = int(packet[0])
                if not 1 <= count <= width:
                    raise RuntimeError("Invalid paired token count")
                update(i, packet[1 : count + 1].tolist(), width)
        g.sync()
        self.active_slots = 0
        return out, first, end
