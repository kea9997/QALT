"""Single-device INT4 adapter for the Glimmer chat runtime."""

import gc
import time
from pathlib import Path

from . import sm86_kv
from .draft_policy import DraftPolicy
from .guards import (
    PhraseLoopGuard,
    RepeatTokenGuard,
    check_finite_logits,
    max_repeat_token_limit,
)
from .host_prefix import frontier, reusable
from .number_grammar import NumberGrammar, load_vocabulary
from .nvfp4 import _FINAL, _SELF, STOP, VOCAB, AnswerBudget, DecodeOptions, Sampler
from .selective_prefill import select_prompt_tokens
from .vision import IMAGE_TOKEN_ID

try:
    import torch

    from . import tree
    from .engine import Glimmer, local_capacity
except (ImportError, OSError) as exc:
    # tree and engine load kernels.so through ops at import time.
    _backend_error = exc
    Glimmer = None


class Sm86Engine:
    branch = None
    capture_at = 0

    def __init__(
        self,
        model,
        ctx=262144,
        chunk=None,
        graphs=True,
        assistant=None,
        *,
        device=1,
        number_grammar=True,
        answer_budget=True,
        prefill_cache=False,
        warm_snapshot=None,
    ):
        if Glimmer is None:
            raise RuntimeError(
                "SM86 INT4 requires torch and a loadable glimmer/kernels.so"
            ) from _backend_error
        self.model_path = Path(model)
        self.assistant_path = Path(assistant) if assistant else None
        self.ctx = ctx
        self.chunk = min(ctx, 2048) if chunk is None else chunk
        self.local_cap = local_capacity(ctx, self.chunk)
        self.device = device
        self.answer_budget = answer_budget
        self.number_grammar = number_grammar
        self.number_vocab = load_vocabulary(model) if number_grammar else None
        self.decode_options = DecodeOptions(
            adaptive=True,
            fused_mlp=True,
            shared_kv=True,
            native_lookup=True,
            calibration=0,
        )
        self.host_prefix = self.edit_cache = self.block_kv = None
        self.branch = None
        self.capture_at = 0
        self._clear_active()
        if warm_snapshot is not None and warm_snapshot.matches(
            model, assistant, ctx, self.chunk, device
        ):
            self.inner = warm_snapshot.build_inner(device=device, graphs=graphs)
            return
        self.inner = Glimmer(
            model,
            ctx=ctx,
            devices=(device,),
            chunk=self.chunk,
            graphs=graphs,
            assistant=assistant,
            pipeline=False,
            parallel=False,
            prefill_cache=prefill_cache,
            kv_mode=sm86_kv.mode(),
        )

    @property
    def g(self):
        # Expose the runtime's two GPU operations without a reference cycle.
        return self

    @property
    def _draft_key(self):
        return self.inner.draft

    def free_memory(self):
        return torch.cuda.mem_get_info(self.device)[0]

    def close(self):
        self.clear_prefix()
        if self.inner is None:
            return
        with torch.cuda.device(self.device):
            inner, self.inner = self.inner, None
            if inner.draft is not None:
                inner.draft.graph = None
                inner.draft = None
            # Do not keep the final stage alive in a loop variable across
            # empty_cache(). Single-device prefill_stages aliases stages.
            while inner.stages:
                inner.stages.pop().graphs.clear()
            del inner
            gc.collect()
            torch.cuda.empty_cache()

    def _clear_active(self):
        self.previous = ()
        self.previous_draft = None
        self.written = self.draft_floor = 0

    def clear_prefix(self):
        self.branch = None
        if self.host_prefix is not None:
            self.host_prefix.clear()
        self._clear_active()

    def prefix_length(self, prompt, *, recompute_short=False):
        if self.previous_draft != self._draft_key:
            return 0
        previous = self.previous
        if recompute_short and len(prompt) <= 512:
            # Preserve the complete live turn for host archival.
            previous = previous[: max(0, len(prompt) - 65)]
        return reusable(
            previous, prompt, self.written, self.local_cap, self.draft_floor
        )

    def _prefill(self, prompt, cached, sampling, grammar, encoded=None):
        pos = len(prompt)
        begin = max(cached, pos - 2048)
        saved = []
        draft = self.inner.draft
        img_off = 0
        for offset in range(cached, pos, self.chunk):
            ids = prompt[offset : offset + self.chunk]
            chunk_embeds = None
            if encoded is not None:
                count = ids.count(IMAGE_TOKEN_ID)
                if count:
                    chunk_embeds = encoded[img_off : img_off + count]
                    img_off += count
            end = offset + len(ids)
            last = end == pos
            need_taps = draft is not None and end > begin
            if last:
                token, taps = self._last_token(
                    ids,
                    offset,
                    sampling,
                    (),
                    grammar,
                    image_embeds=chunk_embeds,
                    need_taps=need_taps,
                )
            else:
                _, taps = self.inner.run(
                    ids,
                    offset,
                    skip_head=True,
                    image_embeds=chunk_embeds,
                    need_taps=need_taps,
                )
            if end == self.capture_at:
                self.branch = sm86_kv.checkpoint(self.inner.stages[0], end)
            if need_taps:
                saved.append([t[max(0, begin - offset) :] for t in taps])
        if draft is None:
            return token, None, pos
        if not cached or begin > cached:
            draft.reset_window(begin)
        return token, [torch.cat(rows) for rows in zip(*saved)], begin

    @staticmethod
    def _choose(scores, sampling, recent, grammar, *, preserve_stop=False, token=None):
        # Copy a single selected row only for CPU sampling or a masked winner.
        logits = None
        if token is None and sampling is None:
            token = int(scores.argmax().item())
        elif token is None:
            logits = scores.float().cpu().numpy()
            token = int(logits.argmax()) if preserve_stop else None
            if token not in STOP:
                token = sampling.select(logits, recent)
        if grammar and not grammar.consume(token):
            if logits is None:
                logits = scores.float().cpu().numpy()
            check_finite_logits(logits, "numeric_argmax")
            token = grammar.select(logits)
        return token

    def _sample_numeric(self, scores, sampling, recent):
        # Raw graph output remains on device. Use the same row/step RNG as
        # ordinary verification and fetch just the row that violates grammar.
        stage = self.inner.stages[-1]
        with torch.cuda.device(self.device):
            stage.prepare_sampling(sampling, recent)
            buffers = stage.sample_bufs
            return buffers.finish(buffers(scores), sampling, recent).tolist()

    def _last_token(
        self, ids, pos, sampling, recent, grammar, *, image_embeds=None, need_taps=None
    ):
        # G16 preserves greedy stops at prefill and at the forced user boundary.
        raw = sampling is not None or grammar is not None
        result, taps = self.inner.run(
            ids, pos, return_logits=raw, image_embeds=image_embeds, need_taps=need_taps
        )
        if not raw:
            return result[0], taps
        token = self._choose(result[0], sampling, recent, grammar, preserve_stop=True)
        return token, taps

    def generate(
        self,
        prompt,
        limit,
        *,
        on_tokens=None,
        on_prefix=None,
        stop_when=None,
        sampling: Sampler | None = None,
        selective_prefill=None,
        max_repeat_token=None,
        reuse=False,
        tools=False,
        concise=False,
        images=None,
        draft_mode="auto",
    ) -> tuple[list[int], dict]:
        # Publish a prefix only after the final flush. Even callback failures
        # must invalidate the previous turn, whose ring may now be overwritten.
        try:
            # Patch IDs alone cannot distinguish two images with the same grid.
            reuse = reuse and not images
            if draft_mode not in ("auto", "on", "off"):
                raise ValueError("draft_mode must be auto, on or off")
            selected = False
            if (
                not images
                and selective_prefill is not None
                and selective_prefill.enabled
            ):
                selection = select_prompt_tokens(prompt, selective_prefill)
                if selection.applied:
                    prompt, selected = selection.tokens, True
            if not prompt or limit <= 0 or len(prompt) + limit > self.ctx:
                raise ValueError("Prompt and generation must fit --ctx")
            if min(prompt) < 0 or max(prompt) >= VOCAB:
                raise ValueError("Invalid prompt tokens")
            start = time.perf_counter()
            cached = (
                self.prefix_length(prompt, recompute_short=not concise) if reuse else 0
            )
            dynamic = getattr(self.inner, "elastic_kv", False) is True
            stage = self.inner.stages[0] if dynamic else None
            self.capture_at = 0
            branch = self.branch
            self.branch = None
            if dynamic:
                # Verification may touch 16 rows even if the last token stops early.
                sm86_kv.reserve(stage, len(prompt) + limit + 16, len(self.previous))
                if (
                    reuse
                    and not selected
                    and self.previous
                    and self.previous_draft is self._draft_key
                ):
                    if (
                        branch
                        and branch.matches(self.previous, prompt)
                        and cached < branch.end
                    ):
                        branch.restore(stage)
                        cached = branch.end
                        self.written = self.draft_floor = cached
                        self.branch = branch
                    elif cached and branch and branch.end <= cached:
                        self.branch = branch
                    if not cached:
                        self.capture_at = frontier(self.previous, prompt, self.chunk)
            shared = self.branch is not None and self.branch.end == cached
            host_action, host_bytes, host_ms = None, 0, 0
            if self.host_prefix is not None and not shared:
                if cached < len(self.previous):
                    before = time.perf_counter()
                    host_bytes = self.host_prefix.save(self)
                    if host_bytes:
                        host_action = "save"
                        host_ms = (time.perf_counter() - before) * 1000
                if reuse:
                    restored = self.host_prefix.maybe_restore(self, prompt, cached)
                    if restored is not None:
                        cached, host_bytes, host_ms = restored
                        host_action = "restore"
                        self.branch = None
                        self.capture_at = 0
        finally:
            written, floor = self.written, self.draft_floor
            self._clear_active()

        if on_prefix is not None:
            on_prefix(cached)
        pos = len(prompt)
        written = max(pos, written if cached else 0)
        floor = floor if cached else 0
        grammar = (
            NumberGrammar.for_prompt(self.number_vocab, prompt)
            if self.number_grammar and not tools
            else None
        )
        budget = (
            AnswerBudget(limit, numeric=bool(grammar), concise=concise)
            if self.answer_budget and not tools and limit >= 32
            else None
        )
        repeat = RepeatTokenGuard(
            max_repeat_token_limit() if max_repeat_token is None else max_repeat_token
        )
        phrase = PhraseLoopGuard()
        recovered = False
        draft = self.inner.draft
        drafting = draft is not None and draft_mode != "off"
        policy = DraftPolicy() if drafting and draft_mode == "auto" else None
        temperature = (
            1.2
            if sampling is not None
            and 0.35 <= sampling.temperature <= 0.75
            and self.decode_options.calibration == 0
            else 1.0
        )
        # The device sampler is limited to 256 candidates. Numeric requests
        # also retain raw rows so masking never needs to replay a KV write.
        raw = grammar is not None or (sampling is not None and sampling.top_k > 256)
        encoded = None
        if images:
            from .vision_sm86 import encode_images

            count = prompt.count(IMAGE_TOKEN_ID)
            if not count:
                raise ValueError("Missing image tokens in prompt")
            encoded = encode_images(self.model_path, images, self.device)
            if count != len(encoded):
                raise ValueError("Image token count does not match embedding rows")
        try:
            token, taps, begin = self._prefill(
                prompt, cached, sampling, grammar, encoded
            )
        finally:
            release = getattr(self.inner, "release_prefill_scratch", None)
            if release is not None:
                release()
        del encoded
        if draft is not None and begin > cached:
            floor = begin
        first = time.perf_counter()
        out = [token]
        repeat.observe(token)
        phrase.observe(token)
        if on_tokens:
            on_tokens(out)
        steps = proposed = accepted = transition = tail_steps = 0
        widths = {8: 0, 12: 0, 16: 0}
        if drafting:
            history = torch.empty(pos + limit, dtype=torch.int32, device="cpu")
            history[:pos] = torch.tensor(prompt, dtype=torch.int32)
            filled = pos

        while (
            len(out) < limit
            and out[-1] not in STOP
            and not repeat.tripped
            and not phrase.tripped
        ):
            if stop_when is not None and stop_when(out):
                break
            remaining = limit - len(out)
            paused = bool(policy and policy.left)
            force = budget is not None and budget.pending
            verify = drafting and not (paused or force) and pos + 16 <= self.ctx
            if verify and remaining == 1:
                tail_steps += 1
                verify = False
            tick = time.perf_counter()
            batch, layout, edges = [out[-1]], None, {}
            if verify:
                lattice = draft.propose(taps, begin, pos, out[-1])
                if pos >= 16:
                    for token in out[filled - len(prompt) :]:
                        history[filled] = token
                        filled += 1
                    batch, layout, edges = tree.fitted(
                        lattice, history, filled, temp=temperature
                    )
                else:
                    # Tree attention needs 16 prefix rows. Use a linear chain
                    # for the first few positions of a very short prompt.
                    batch.extend(tree.chain(*tree.unpack(lattice)))
                    edges = {(i, t): i + 1 for i, t in enumerate(batch[1:])}
                widths[16] += 1
                proposed += 15
            elif draft is not None and (drafting or reuse):
                # Consume lazy taps before another replay can reuse their buffer.
                draft.flush(taps, begin, pos)

            if force:
                transition = len(out)
                batch.extend(_FINAL)
                if grammar:
                    for marker in _FINAL:
                        grammar.consume(marker)
                token, taps = self._last_token(
                    batch, pos, sampling, out[-128:], grammar
                )
                out.extend(_FINAL)
                out.append(token)
                budget = None
                used = len(batch)
            else:
                recent = out[-128:] if sampling else ()
                predictions, taps = self.inner.run(
                    batch,
                    pos,
                    decode=True,
                    all_logits=verify,
                    tree_info=layout,
                    sampling=None if raw else sampling,
                    recent=recent,
                    return_logits=raw,
                )
                sampled = None
                if grammar and sampling and sampling.top_k <= 256:
                    sampled = self._sample_numeric(predictions, sampling, recent)
                path = []
                node = 0
                while node is not None:
                    path.append(node)
                    constrained = grammar.reselections if grammar else 0
                    token = (
                        self._choose(
                            predictions[node],
                            sampling,
                            out[-128:],
                            grammar,
                            token=sampled[node] if sampled is not None else None,
                        )
                        if raw
                        else predictions[node]
                    )
                    if budget and not budget.done:
                        budget.clip(out, [token])
                    out.append(token)
                    hit = repeat.observe(token) or phrase.observe(token)
                    if (
                        hit
                        and budget
                        and not budget.done
                        and tuple(out[:3]) == _SELF
                        and 200007 not in out
                    ):
                        budget.done = budget.pending = True
                        repeat.reset()
                        phrase.reset()
                        recovered = True
                    if (
                        hit
                        or token in STOP
                        or len(out) == limit
                        or (budget and budget.pending)
                        or (grammar and grammar.reselections != constrained)
                    ):
                        break
                    node = edges.get((node, token))
                used = len(path)
                if layout is not None:
                    taps = tree.commit(self.inner.stages, taps, path, pos)
                accepted += used - 1
                if policy:
                    elapsed = time.perf_counter() - tick
                    boundary = any(t in (200007, 200023) for t in out[-used:])
                    if verify:
                        policy.verified(used - 1, elapsed, limit - len(out), boundary)
                    elif paused:
                        policy.target(elapsed, boundary)
            # Graphs may have overwritten the full speculative width, even
            # though only the selected path is part of the logical prefix.
            written = max(written, pos + len(batch))
            begin, pos = pos, pos + used
            steps += 1
            if on_tokens:
                on_tokens(out)

        if reuse and draft is not None:
            draft.flush(taps, begin, pos)
            floor = max(floor, draft.origin)
        end = time.perf_counter()
        stats = {
            "prompt": len(prompt),
            "generated": len(out),
            "steps": steps,
            "proposed": proposed,
            "accepted": accepted,
            "cached": cached,
            "shared_prefix": cached if shared else 0,
            "global_kv_tokens": stage.global_cap if dynamic else self.ctx,
            "global_kv_format": "int8"
            if dynamic and stage.kv_mode == "int8"
            else "fp16",
            "ttft": round(first - start, 4),
            "prefill_s": first - start,
            "decode_s": end - first,
            "pp": round((len(prompt) - cached) / max(first - start, 1e-6), 2),
            "tg": round((len(out) - 1) / max(end - first, 1e-6), 2),
            "host_action": host_action,
            "host_bytes": host_bytes,
            "host_ms": host_ms,
            "allocated_gib": round(torch.cuda.memory_allocated(self.device) / 2**30, 3)
            if torch.cuda.is_available()
            and 0 <= self.device < torch.cuda.device_count()
            else 0.0,
            "chunk": self.chunk,
            "native_attention": True,
            "native_draft_head": False,
            "device_steps": 0,
            "fused_steps": 0,
            "lookup_steps": 0,
            "tail_steps": tail_steps,
            "compact_steps": 0,
            "verify_widths": widths,
            "draft_mode": draft_mode if draft is not None else "off",
            "draft_pauses": policy.pauses if policy else 0,
            "draft_paused_steps": policy.paused_steps if policy else 0,
            "number_grammar": grammar is not None,
            "constrained_steps": grammar.reselections if grammar else 0,
            "answer_transition": transition,
            "concise": concise,
            "repeat_breaker": repeat.tripped or phrase.tripped,
            "phrase_recovered": recovered,
            "sparse_global": False,
            "block_kv_assembled": False,
            "selective_prefill": selected,
        }
        if reuse:
            self.previous = tuple(prompt) + tuple(out[:-1])
            self.previous_draft = self._draft_key
            self.written, self.draft_floor = written, floor
        return out, stats
