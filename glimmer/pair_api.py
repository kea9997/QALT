"""Coalesce independent text chats without moving CUDA calls off the owner thread."""

import time

from .number_grammar import NumberGrammar
from .pair_decode import PairDecoder, slot_capacity


def eligible(req):
    if not isinstance(req, dict):
        return False
    messages = req.get("messages")
    k = req.get("top_k")
    # This is only the queue filter. Full validation and tool normalization
    # happen before admitting either request to the GPU.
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
    """Only the primary stream owns the dashboard live row. Record both on finish."""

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
        if any(e.prefix_length(ids) >= 2048 for ids, *_ in ready):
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

    flows, callbacks, options = [], [], []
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

    deferred = DeferredMonitor(server.dashboard) if server.dashboard else None

    def finish(i, tokens, first_s, end_s):
        done = jobs[i][2]
        if done.done():
            return
        if i in disconnected:
            done.set_result(None)
            return
        if pair.errors[i] is not None:
            fail(i, pair.errors[i])
            return
        rt.active_since = started
        pp, dec = pair.prefill[i], end_s - first_s
        n, count = len(ready[i][0]), len(tokens)
        stats = {
            "prompt": n,
            "generated": count,
            "cached": 0,
            "ttft": first_s,
            "prefill_s": pp,
            "decode_s": dec,
            "pp": round(n / max(pp, 1e-6), 2),
            "tg": round((count - 1) / max(dec, 1e-6), 2),
            "draft_mode": "paired",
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
        # Cross-turn tool recovery may run another forward pass. Wait for
        # both graphs to finish before reusing either lane's scratch space.
        if not ready[i][4] or not api.recent_turn_tool_signatures(ready[i][3]):
            finish(i, tokens, first_s, end_s)

    try:
        for i, (
            (handler, req, _),
            (ids, limit, short, messages, functions),
        ) in enumerate(zip(jobs, ready)):
            handler.streaming = False
            handler.monitor = deferred if i else server.dashboard
            flow = handler.completion_flow(
                rt, ids, functions, limit, req, short, messages
            )
            flows.append(flow)
            try:
                _, opts = next(flow)
            except OSError:
                # A disconnect during SSE headers must not fail the other lane.
                disconnected.add(i)
                callbacks.append(None)
                options.append({})
            else:
                callbacks.append(opts["on_tokens"])
                options.append(opts)
        if len(disconnected) == 2:
            for _, _, done in jobs:
                done.set_result(None)
            return True
        out, first, end = pair.generate(
            [r[0] for r in ready],
            [r[1] for r in ready],
            emit,
            [r[2] for r in ready],
            on_finish=early,
            sampling=[opt.get("sampling") for opt in options],
            tools=[bool(r[4]) for r in ready],
            stop_when=[
                (
                    lambda tokens, i=i: (
                        i in disconnected
                        or (
                            options[i].get("stop_when")
                            and options[i]["stop_when"](tokens)
                        )
                    )
                )
                for i in range(2)
            ],
        )
        for i in range(2):
            finish(i, out[i], first[i], end[i])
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
        if deferred:
            deferred.flush()
            server.dashboard.sync()
    return True
