"""Coalesce independent text chats without moving CUDA calls off the owner thread."""

import time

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


class DeferredMonitor:
    """Only the primary stream owns the dashboard live row. Record each on finish."""

    def __init__(self, board):
        self.board = board
        self.result = None

    def begin(self, *args):
        self.args = args

    def progress(self, count):
        pass

    def prefix(self, cached):
        pass

    def finish(self, *args):
        self.result = args

    def flush(self):
        if self.result is not None:
            self.board.begin(*self.args)
            self.board.finish(*self.result)


def try_pair(server, jobs, api):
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
        if any(e.prefix_length(ids) >= 2048 for ids, *_ in ready):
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
        if hasattr(pair, "reserve_batch") and not pair.reserve_batch(
            [len(row[0]) + row[1] + 15 for row in ready]
        ):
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
    jobs = list(jobs)
    nslots = getattr(pair, "max_slots", 2)
    jobs.extend([None] * (nslots - len(jobs)))
    ready.extend([None] * (nslots - len(ready)))
    flows = [None] * nslots
    callbacks = [None] * nslots
    options = [None] * nslots
    budget_blocked = set()
    deferred = []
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
            "lookup_steps": 0,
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
        handler.monitor = server.dashboard
        if i and server.dashboard:
            handler.monitor = DeferredMonitor(server.dashboard)
            deferred.append(handler.monitor)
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
                if not row or e.prefix_length(row[0]) >= 2048:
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
        if i >= len(pair.slots) and (tokens > 65536 or not pair.grow(i)):
            budget_blocked.add(i)
            return
        if tokens > pair.slots[i].ctx or (
            hasattr(pair, "reserve_lane") and not pair.reserve_lane(i, tokens)
        ):
            budget_blocked.add(i)
            return
        if pending.get_nowait() is not candidate:
            raise RuntimeError("Unexpected queue consumer")
        blocked = None
        budget_blocked.clear()
        admitted += 1
        if flows[i]:
            flows[i].close()
        jobs[i], ready[i] = candidate, row
        return open_lane(i)

    try:
        lanes = [open_lane(i) if jobs[i] else LaneRequest(None, 0) for i in range(2)]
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
        for job in jobs:
            if job is not None and not job[2].done():
                job[2].set_exception(RuntimeError("Batch aborted"))
        for flow in flows:
            if flow is not None:
                flow.close()
        rt.active_since = None
        rt.last = time.monotonic()
        for monitor in deferred:
            monitor.flush()
        if server.dashboard:
            server.dashboard.sync()
    return True
