"""Coalesce independent text chats without moving CUDA calls off the owner thread."""

import time
from itertools import permutations

from .number_grammar import NumberGrammar
from .pair_decode import LaneRequest, PairDecoder, slot_capacity


def eligible(req):
    if not isinstance(req, dict):
        return False
    messages = req.get("messages")
    k = req.get("top_k")
    # This is only the queue filter. Full validation and tool normalization
    # happen before admitting a request to the GPU.
    return (
        not any(req.get(k) for k in ("stop", "selective_prefill", "functions"))
        and req.get("draft_mode", "auto") in ("auto", "on")
        and (k is None or (type(k) is int and 1 <= k <= 256))
        and isinstance(messages, list)
        and bool(messages)
        and all(
            isinstance(m, dict)
            and m.get("role") in ("user", "system", "developer", "assistant", "tool")
            and (
                isinstance(m.get("content"), str)
                or (
                    isinstance(m.get("content"), list)
                    and all(
                        isinstance(p, dict)
                        and p.get("type") in ("text", "input_text", "output_text")
                        for p in m["content"]
                    )
                )
                or (m.get("role") == "assistant" and m.get("tool_calls"))
            )
            for m in messages
        )
        and messages[-1]["role"] in ("user", "tool")
    )


def prepare(api, rt, req, slot):
    if not eligible(req):
        return None
    messages, tools, functions, limit, effort = api.normalize(
        req, model_id=api.active_model(rt)
    )
    if api.extract_image_urls(messages):
        return None
    ids, short = api.prepare_request(
        rt.tok,
        messages,
        effort,
        limit,
        tools=tools or None,
        concise=rt.concise,
        ctx=rt.ctx,
    )
    if len(ids) + limit + 15 > (min(rt.ctx, 65536) if slot else rt.ctx):
        return None
    if NumberGrammar.for_prompt(rt.engine.number_vocab, ids):
        return None
    return ids, limit, short, messages, functions


class LaneMonitor:
    """Record each completion immediately. Only one live turn owns the console."""

    def __init__(self, board):
        self.board = board
        self.active = self.first = None

    def begin(self, source, count, effort, effort_source):
        self.start = time.perf_counter()
        self.active = {
            "source": source,
            "prompt_tokens": count,
            "cached_tokens": 0,
            "new_tokens": count,
            "generated_tokens": 0,
            "phase": "prefilling",
            "ttft_s": None,
            "live_decode_tok_s": 0,
            "reasoning_effort": effort,
            "effort_source": effort_source,
        }
        self._claim()

    def _claim(self):
        t = self.board.telemetry
        with t.lock:
            if t.active is None:
                t.active = self.active
                t.turn_start = self.start
                t.engine.update(loaded=True, state="prefilling")
            return t.active is self.active

    def progress(self, count):
        now = time.perf_counter()
        if self.first is None:
            self.first = now
        if self._claim() and (count == 1 or now > self.first):
            self.board.telemetry.token(count - 1, self.first, now, False)

    def prefix(self, cached):
        if self._claim():
            self.board.prefix(cached)

    def finish(self, stats, reason, calls):
        try:
            return self.board.finish(stats, reason, calls, active=self.active)
        finally:
            self.close()

    def close(self):
        t = self.board.telemetry
        with t.lock:
            if t.active is self.active:
                t.active = None


def session_label(job):
    value = getattr(job[0], "session_label", "") if job else ""
    return value if isinstance(value, str) else ""


def prefer_serial(engine, job, ids):
    # Untagged users retain the legacy long-prefix fast path. Do not
    # consult a different namespace before the lane has switched.
    if session_label(job):
        return False
    if hasattr(engine, "matches_session") and not engine.matches_session(""):
        return False
    return engine.prefix_length(ids) >= 2048


def same_session(lane, job):
    label = session_label(job)
    return bool(
        label and hasattr(lane, "matches_session") and lane.matches_session(label)
    )


def sticky_order(pair, jobs, ready):
    """Match admitted requests to their resident KV without reordering the queue."""
    default = tuple(range(len(jobs)))
    if not all(session_label(job) for job in jobs):
        return default
    best, score = default, 0
    for indices in permutations(range(len(pair.slots)), len(jobs)):
        count = 0
        for index, job, row in zip(indices, jobs, ready):
            lane = pair.slots[index]
            if len(row[0]) + row[1] + 15 > lane.ctx:
                break
            count += int(same_session(lane, job))
        else:
            if count > score:
                best, score = indices, count
    return best


def try_pair(server, jobs, api):
    jobs = list(jobs)
    rt = server.runtime
    if (len(jobs) == 2 and not eligible(jobs[1][1])) or getattr(
        getattr(rt, "selective_prefill_cfg", None), "enabled", False
    ):
        return False
    if rt.engine is None:
        # Let the normal load path validate requests and report load errors.
        return False
    e = rt.engine
    if (
        getattr(e, "sparse_global", False)
        or not e.draft
        or not e.draft.head
        or rt.legacy_decode
    ):
        return False
    try:
        ready = [prepare(api, rt, job[1], i) for i, job in enumerate(jobs)]
        if not all(ready):
            return False
        if any(prefer_serial(e, job, row[0]) for job, row in zip(jobs, ready)):
            return False
        pair = getattr(e, "pair_decoder", None)
        capacity = pair.slots[1].ctx if pair else slot_capacity(e, e.g.free_memory())
        if not capacity or (
            len(jobs) == 2 and len(ready[1][0]) + ready[1][1] + 15 > capacity
        ):
            return False
        if pair is None:
            pair = e.pair_decoder = PairDecoder(
                e, max_slots=getattr(server, "max_batch_size", 4)
            )
        assigned = sticky_order(pair, jobs, ready)
        lengths = [0] * (max(assigned) + 1)
        for i, row in zip(assigned, ready):
            lengths[i] = len(row[0]) + row[1] + 15
        if hasattr(pair, "reserve_batch") and not pair.reserve_batch(lengths):
            return False
    except (
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        api.TemplateError,
        RecursionError,
        MemoryError,
    ):
        return False

    # The driver is the only queue consumer. Never bypass an incompatible
    # head, even when the other physical slot has more room.
    nslots = getattr(pair, "max_slots", 2)
    incoming = list(zip(assigned, jobs, ready))
    jobs, ready = [None] * nslots, [None] * nslots
    for i, job, row in incoming:
        jobs[i], ready[i] = job, row
    flows = [None] * nslots
    callbacks = [None] * nslots
    options = [None] * nslots
    budget_blocked = set()
    monitors = [None] * nslots
    blocked = None
    draining = False
    admitted = sum(j is not None for j in jobs)

    def stop(i, tokens):
        nonlocal draining
        if i in disconnected:
            return True
        hook = options[i].get("stop_when")
        if hook and hook(tokens):
            draining = True
            return True
        return False

    disconnected = set()
    rt.begin()
    started = rt.active_since

    def fail(i, exc):
        if jobs[i] is None:
            return
        handler, _, done = jobs[i]
        if done.done():
            return
        try:
            if i not in disconnected:
                err = api.generation_error(exc)
                if getattr(handler, "streaming", False):
                    handler.event(err)
                    handler.event(None)
                else:
                    handler.reply(500, err)
        except OSError:
            pass
        if monitors[i]:
            monitors[i].close()
        done.set_result(None)

    def emit(i, tokens):
        if i not in disconnected:
            try:
                callbacks[i](tokens)
            except OSError:
                disconnected.add(i)

    def finish(i, tokens, first_s, end_s):
        if jobs[i] is None:
            return
        done = jobs[i][2]
        if done.done():
            return
        if i in disconnected:
            if monitors[i]:
                monitors[i].close()
            done.set_result(None)
            return
        if pair.errors[i] is not None:
            fail(i, pair.errors[i])
            return
        rt.active_since = started + pair.starts[i]
        pp, dec = pair.prefill[i], end_s - first_s
        n, count = len(ready[i][0]), len(tokens)
        stats = {
            "prompt": n,
            "generated": count,
            "cached": pair.cached[i],
            "ttft": first_s - pair.starts[i],
            "prefill_s": pp,
            "decode_s": dec,
            "pp": round((n - pair.cached[i]) / max(pp, 1e-6), 2),
            "tg": round((count - 1) / max(dec, 1e-6), 2),
            "draft_mode": "paired"
            if pair.paired[i]
            else jobs[i][1].get("draft_mode", "auto"),
            "chunk_yields": pair.chunk_yields[i],
            "batch_index": pair.ordinals[i],
            "batch_size": pair.batch_width[i] if hasattr(pair, "batch_width") else 2,
            "proposed": pair.proposed[i],
            "accepted": pair.accepted[i],
            "steps": pair.steps[i],
            "verify_widths": pair.widths[i],
            "lookup_steps": pair.edit_steps[i] if hasattr(pair, "edit_steps") else 0,
            "fused_steps": pair.steps[i],
        }
        try:
            flows[i].send((tokens, stats))
        except StopIteration:
            done.set_result(None)
        except (ValueError, OSError) as exc:
            fail(i, exc)
        finally:
            rt.active_since = started

    def early(i, tokens, first_s, end_s):
        nonlocal draining
        # Cross-turn tool recovery may run another forward pass. Wait for
        # all graphs to finish before reusing either lane's scratch space.
        if not ready[i][4] or not api.recent_turn_tool_signatures(ready[i][3]):
            finish(i, tokens, first_s, end_s)
        else:
            draining = True

    def open_lane(i):
        handler, req, _ = jobs[i]
        ids, limit, short, messages, functions = ready[i]
        disconnected.discard(i)
        handler.streaming = False
        handler.monitor = monitors[i] = (
            LaneMonitor(server.dashboard) if server.dashboard else None
        )
        flow = handler.completion_flow(rt, ids, functions, limit, req, short, messages)
        flows[i] = flow
        try:
            _, opts = next(flow)
        except OSError:
            disconnected.add(i)
            opts = {}
        callbacks[i] = opts.get("on_tokens")
        options[i] = opts
        return LaneRequest(
            ids,
            limit,
            short,
            opts.get("sampling"),
            bool(functions),
            lambda tokens: stop(i, tokens),
            session_label(jobs[i]),
        )

    def refill(i):
        nonlocal blocked, admitted
        # Guarded and cross-turn recovery requires exclusive access to slot
        # zero. Drain the pair before running the existing recovery code.
        if jobs[i] is not None and not jobs[i][2].done():
            return
        pending = getattr(server, "pending", None)
        if (
            pending is None
            or draining
            or any(pair.errors)
            or admitted >= 32
            or blocked is False
            or getattr(server, "closing", False)
        ):
            return
        if blocked is None:
            with pending.mutex:
                if not pending.queue:
                    return
                candidate = pending.queue[0]
            try:
                row = prepare(api, rt, candidate[1], 0)
                if not row or prefer_serial(e, candidate, row[0]):
                    blocked = False
                    return
            except (
                KeyError,
                ValueError,
                TypeError,
                AttributeError,
                api.TemplateError,
                RecursionError,
                MemoryError,
            ):
                blocked = False
                return
            blocked = candidate, row
        candidate, row = blocked
        tokens = len(row[0]) + row[1] + 15
        if i in budget_blocked:
            return
        # Leave the queue head in place if the same sweep is about to
        # offer its own free physical slot. Never skip a waiting request.
        if session_label(candidate) and not (
            i < len(pair.slots) and same_session(pair.slots[i], candidate)
        ):
            for j in range(i + 1, len(pair.slots)):
                if (
                    j not in budget_blocked
                    and (jobs[j] is None or jobs[j][2].done())
                    and tokens <= pair.slots[j].ctx
                    and same_session(pair.slots[j], candidate)
                ):
                    return
        if i >= len(pair.slots) and (tokens > 65536 or not pair.grow(i)):
            budget_blocked.add(i)
            return
        if tokens > pair.slots[i].ctx or (
            hasattr(pair, "reserve_lane") and not pair.reserve_lane(i, tokens)
        ):
            budget_blocked.add(i)
            return
        # Preparation and VRAM reservation can overlap a shutdown request.
        # The owner is the sole consumer, so this check commits admission.
        if getattr(server, "closing", False):
            return
        if pending.get_nowait() is not candidate:
            raise RuntimeError("Unexpected queue consumer")
        blocked = None
        budget_blocked.clear()
        admitted += 1
        jobs[i], ready[i] = candidate, row
        if flows[i]:
            flows[i].close()
        if monitors[i]:
            monitors[i].close()
        return open_lane(i)

    try:
        lanes = [open_lane(i) for i in assigned]
        if len(lanes) == 1:
            lanes.append(LaneRequest(None, 0))
        if len(disconnected) == admitted:
            for job in jobs:
                if job:
                    job[2].set_result(None)
            return True
        out, first, end = pair.generate(
            [r.ids for r in lanes],
            [r.limit for r in lanes],
            emit,
            [r.concise for r in lanes],
            on_finish=early,
            refill=refill,
            reuse_primary=(admitted == 1),
            sessions=[r.session for r in lanes],
            initial_slots=assigned,
            sampling=[r.sampling for r in lanes],
            tools=[r.tools for r in lanes],
            stop_when=[r.stop_when for r in lanes],
        )
        for i in range(nslots):
            finish(i, out[i], first[i], end[i])
    except (MemoryError, RuntimeError, ValueError, OSError) as exc:
        if isinstance(exc, (MemoryError, RuntimeError)):
            rt.unload()
        for i in range(nslots):
            fail(i, exc)
    finally:
        if hasattr(pair, "live_lanes"):
            pair.live_lanes = []
        for job in jobs:
            if job is not None and not job[2].done():
                job[2].set_exception(RuntimeError("Batch aborted"))
        try:
            for flow in flows:
                if flow is not None:
                    flow.close()
        finally:
            rt.active_since = None
            rt.last = time.monotonic()
            if server.dashboard:
                server.dashboard.sync()
    return True
