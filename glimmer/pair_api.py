"""Coalesce independent text chats without moving CUDA calls off the owner thread."""

import time

from .number_grammar import NumberGrammar
from .pair_decode import PairDecoder, slot_capacity


def eligible(req):
    if not isinstance(req, dict) or req.get("temperature") not in (None, 0):
        return False
    messages = req.get("messages")
    return (
        not any(req.get(k) for k in ("tools", "stop", "selective_prefill", "functions"))
        and req.get("draft_mode", "auto") in ("auto", "on")
        and isinstance(messages, list)
        and 0 < len(messages) <= 2
        and all(
            isinstance(m, dict)
            and isinstance(m.get("content"), str)
            and m.get("role") in ("user", "system", "developer")
            for m in messages
        )
        and messages[-1]["role"] == "user"
    )


def prepare(api, rt, req, slot):
    if not eligible(req):
        return None
    messages, tools, functions, limit, effort = api.normalize(
        req, model_id=api.active_model(rt)
    )
    if tools or functions or api.resolve_sampling(req, False) is not None:
        return None
    ids, short = api.prepare_request(
        rt.tok, messages, effort, limit, concise=rt.concise, ctx=rt.ctx
    )
    if len(ids) + limit + 15 > (min(rt.ctx, 65536) if slot else rt.ctx):
        return None
    if NumberGrammar.for_prompt(rt.engine.number_vocab, ids):
        return None
    return ids, limit, short, messages


class DeferredMonitor:
    """Only the primary stream owns the dashboard live row. Record both on finish."""

    def __init__(self, board):
        self.board = board

    def begin(self, *args):
        self.args = args

    def progress(self, count):
        pass

    def prefix(self, cached):
        pass

    def finish(self, *args):
        self.board.begin(*self.args)
        return self.board.finish(*args)


def try_pair(server, jobs, api):
    rt = server.runtime
    if not eligible(jobs[1][1]) or getattr(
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
        if any(e.prefix_length(ids) >= 512 for ids, *_ in ready):
            return False
        pair = getattr(e, "pair_decoder", None)
        capacity = pair.slots[1].ctx if pair else slot_capacity(e, e.g.free_memory())
        if len(ready[1][0]) + ready[1][1] + 15 > capacity:
            return False
        if pair is None:
            pair = e.pair_decoder = PairDecoder(e)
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

    flows, callbacks = [], []
    disconnected = set()
    rt.begin()
    started = rt.active_since

    def fail(i, exc):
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

    try:
        for i, ((handler, req, _), (ids, limit, short, messages)) in enumerate(
            zip(jobs, ready)
        ):
            handler.streaming = False
            handler.monitor = (
                DeferredMonitor(server.dashboard)
                if i and server.dashboard
                else server.dashboard
            )
            flow = handler.completion_flow(rt, ids, {}, limit, req, short, messages)
            flows.append(flow)
            try:
                _, opts = next(flow)
            except OSError:
                # A disconnect during SSE headers must not fail the other lane.
                disconnected.add(i)
                callbacks.append(None)
            else:
                callbacks.append(opts["on_tokens"])
        if len(disconnected) == 2:
            for _, _, done in jobs:
                done.set_result(None)
            return True
        out, first, end = pair.generate(
            [r[0] for r in ready], [r[1] for r in ready], emit, [r[2] for r in ready]
        )
        for i, (_, _, done) in enumerate(jobs):
            if i in disconnected:
                done.set_result(None)
                continue
            rt.active_since = started
            pp, dec = pair.prefill[i], end[i] - first[i]
            n, count = len(ready[i][0]), len(out[i])
            stats = {
                "prompt": n,
                "generated": count,
                "cached": 0,
                "ttft": first[i],
                "prefill_s": pp,
                "decode_s": dec,
                "pp": round(n / max(pp, 1e-6), 2),
                "tg": round((count - 1) / max(dec, 1e-6), 2),
                "draft_mode": "paired",
                "proposed": pair.proposed[i],
                "accepted": pair.accepted[i],
                "steps": pair.steps[i],
                "lookup_steps": 0,
                "fused_steps": pair.steps[i],
            }
            try:
                flows[i].send((out[i], stats))
            except StopIteration:
                done.set_result(None)
            except (ValueError, OSError) as exc:
                fail(i, exc)
    except (MemoryError, RuntimeError, ValueError, OSError) as exc:
        if isinstance(exc, (MemoryError, RuntimeError)):
            rt.unload()
        for i in range(2):
            fail(i, exc)
    finally:
        for flow in flows:
            flow.close()
        rt.active_since = None
        rt.last = time.monotonic()
        if server.dashboard:
            server.dashboard.sync()
    return True
