"""Single-user QALT Nano reader with speculative target verification."""

import ctypes as ct
import hashlib
import json
import math
import mmap
import os
import time
from functools import lru_cache
from pathlib import Path

import regex

if __package__:
    from .gguf_index import directory
else:
    import sys

    from gguf_index import directory

    root = str(Path(__file__).resolve().parents[1])
    if root not in sys.path:
        sys.path.insert(0, root)

from glimmer.guards import (
    NonFiniteLogits,
    PhraseLoopGuard,
    RepeatTokenGuard,
    max_repeat_token_limit,
)

HERE = Path(__file__).resolve().parent
MODEL_NAME = "NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf"


def _path(value, env, default):
    return Path(value or os.getenv(env) or default).expanduser().resolve()


class Tekken:
    def __init__(self, md):
        vs = md["tokenizer.ggml.tokens"]
        self.vs = vs
        chars = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        inv = dict(zip(chars, chars))
        for i, b in enumerate(j for j in range(256) if j not in chars):
            inv[b] = 256 + i
        rev = {chr(v): k for k, v in inv.items()}
        self.raw = [s.encode() if i < 1000 else bytes(rev[c] for c in s) for i, s in enumerate(vs)]
        self.rank = {self.raw[i]: i for i in range(1000, len(vs))}
        self.re = regex.compile(
            r"[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])*(?:(?=[\p{L}\p{M}])[^A-Z])+|[^\r\n\p{L}\p{N}]?(?:(?=[\p{L}\p{M}])[^a-z])+(?:(?=[\p{L}\p{M}])[^A-Z])*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )

    @lru_cache(32768)
    def piece(self, s):
        b = s.encode()
        if b in self.rank:
            return (self.rank[b],)
        parts = [bytes([z]) for z in b]
        while len(parts) > 1:
            val, i = min(
                (self.rank.get(p + q, 10**7), j) for j, (p, q) in enumerate(zip(parts, parts[1:]))
            )
            if val == 10**7:
                break
            parts[i : i + 2] = [parts[i] + parts[i + 1]]
        return tuple(self.rank[p] for p in parts)

    def encode(self, text):
        tokens = [i for word in self.re.findall(text) for i in self.piece(word)]
        if b"".join(self.raw[i] for i in tokens) != text.encode():
            raise ValueError("tokenizer mismatch")
        return tokens

    def prompt(self, text):
        return (
            [1, 36] + self.encode('{"reasoning_effort": "low"}') + [37, 3] + self.encode(text) + [4]
        )

    def chat(self, messages):
        seq = [1]
        first = True
        for message in messages:
            role = message["role"]
            text = self.encode(message["content"])
            if role == "user":
                if first:
                    seq += [36] + self.encode('{"reasoning_effort": "low"}') + [37]
                first = False
                seq += [3] + text + [4]
            elif role == "system":
                seq += [17] + text + [18]
            elif role == "assistant":
                seq += text + [2]
            else:
                raise ValueError("text chat only")
        if not messages or messages[-1]["role"] != "user":
            raise ValueError("last message must be user")
        return seq

    def decode(self, ids):
        return b"".join(self.raw[i] for i in ids).decode(errors="replace")


def check(err):
    # CUDA validates the argmax before returning its score to Python.
    if err == b"invalid argmax score or token id":
        raise NonFiniteLogits(err.decode())
    if err:
        raise RuntimeError(err.decode())


class SamplingUnavailable(RuntimeError):
    """The loaded native library only supports greedy decoding."""


def loadlib(so):
    lib = ct.CDLL(str(so))
    for k in [
        "lend",
        "fast",
        "prefix",
        "loadflash",
        "block",
        "keep",
        "pre",
        "open",
        "load",
        "ready",
        "reset",
        "undo",
        "step",
        "draft",
    ]:
        getattr(lib, k + "_nano").restype = ct.c_char_p
    lib.reserve_nano.restype = None
    lib.lend_nano.argtypes = [ct.c_int, ct.POINTER(ct.c_size_t), ct.POINTER(ct.c_size_t)]
    ip, fp = ct.POINTER(ct.c_int), ct.POINTER(ct.c_float)
    sampling = [ct.c_float, ct.c_float, ct.c_int, ct.c_float, ip, ct.c_int,
                ct.c_ulonglong, ct.c_ulonglong]
    for name, args in (
        ("step_sample_nano", [ip, ct.c_int, ct.c_int, ip, fp]),
        ("prefix_sample_nano", [ip, ct.c_int, ct.c_int, ct.c_int, ip, ct.c_int, ip, fp]),
    ):
        fn = getattr(lib, name, None)
        if fn is not None:
            fn.restype = ct.c_char_p
            fn.argtypes = args + sampling
    return lib


def ints(t):
    return (ct.c_int * len(t))(*t)


class Engine:
    def __init__(
        self,
        mtp=True,
        flash=False,
        fast=True,
        *,
        model_path=None,
        mtp_path=None,
        lib_path=None,
        dflash_path=None,
    ):
        path = _path(model_path, "NANO_MODEL_PATH", Path.cwd() / MODEL_NAME)
        head = _path(mtp_path, "NANO_MTP_PATH", Path.cwd() / "mtp.gguf")
        so = _path(lib_path, "NANO_LIB", HERE / "libnano.so")
        self.width = 1
        self._step_out = (ct.c_int * 8)()
        self._step_val = (ct.c_float * 8)()
        self._in1 = (ct.c_int * 1)()
        self._in2 = (ct.c_int * 2)()
        self._draft_out = (ct.c_int * 1)()
        self.lib = lib = loadlib(so)
        self.context_length = lib.context_nano() if hasattr(lib, "context_nano") else 131072
        self.flash = flash
        self.fast = bool(fast)
        check(lib.fast_nano(int(self.fast)))
        self.mtp = mtp = bool(mtp and not flash)
        check(lib.open_nano(2 if flash else int(mtp)))
        for i, f in enumerate([path, head] if mtp else [path]):
            md, tensors, start = directory(f)
            signature = hashlib.sha256(
                json.dumps([tensors, start], sort_keys=True).encode()
            ).hexdigest()
            if signature != (
                "55a426addb56b4648927a6af662c2e7dc22d5312d01677fa0d9973147a77f16d"
                if i
                else "6c3c100c47e658f982bf8d8eeb803fceb134d9fb3643d042337c574df3344c4c"
            ):
                raise ValueError("Unsupported tensor names, layout or dimensions")
            if not i:
                self.tok = Tekken(md)
            if md["general.architecture"] != "nemochonk" or len(tensors) != (29 if i else 1048):
                raise ValueError("wrong model")
            with f.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_COPY) as mm:
                mm.madvise(mmap.MADV_SEQUENTIAL)
                base = ct.addressof(ct.c_byte.from_buffer(mm))
                for k, (shape, ty, off, size) in sorted(tensors.items(), key=lambda t: t[1][2]):
                    if k.startswith("blk."):
                        _, il, key = k.split(".", 2)
                        il = int(il)
                    elif i:
                        continue
                    else:
                        il = -1
                        key = k
                    a, b, c = (*shape, 1, 1)[:3]
                    if start + off + size > len(mm) or not -1 <= il <= 40:
                        raise ValueError(k)
                    check(
                        lib.load_nano(
                            il,
                            key.encode(),
                            ty,
                            a,
                            b,
                            c,
                            ct.c_void_p(base + start + off),
                            ct.c_size_t(size),
                        )
                    )
        if flash:
            f = _path(dflash_path, "NANO_DFLASH_PATH", HERE / "tensor/model.safetensors")
            with (
                f.open("rb") as stream,
                mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_COPY) as buf,
            ):
                if (
                    hashlib.sha256(buf).hexdigest()
                    != "7c0a4ac72bc969c3dcef2f78ad68e23997580f71423c361c5f7cb50af8c071e1"
                ):
                    raise ValueError("unsupported TensorFold drafter")
                start = 8 + int.from_bytes(buf[:8], "little")
                meta = json.loads(buf[8:start])
                base = ct.addressof(ct.c_byte.from_buffer(buf))
                for k, v in meta.items():
                    if k == "__metadata__":
                        continue
                    a, b = v["data_offsets"]
                    check(
                        lib.loadflash_nano(
                            k.encode(), ct.c_void_p(base + start + a), ct.c_size_t(b - a)
                        )
                    )
        check(lib.ready_nano())

    def lend(self, mib):
        """Target free MiB on GPU 1 between requests. Pass zero to restore weights."""
        free, lent = ct.c_size_t(), ct.c_size_t()
        check(self.lib.lend_nano(mib, ct.byref(free), ct.byref(lent)))
        return free.value, lent.value  # free MiB, bytes moved to host memory

    def _tokens(self, t):
        if len(t) == 1:
            self._in1[0] = t[0]
            return self._in1
        if len(t) == 2:
            self._in2[0], self._in2[1] = t
            return self._in2
        return ints(t)

    def step(self, t, nout):
        o, v = self._step_out, self._step_val
        check(self.lib.step_nano(self._tokens(t), len(t), nout, o, v))
        for i in range(nout):
            if not math.isfinite(v[i]):
                raise NonFiniteLogits("non-finite argmax")
        return o[:nout]

    def draft(self, t, logits):
        o = self._draft_out
        check(self.lib.draft_nano(self._tokens(t), len(t), o, int(logits)))
        return o[0] if logits else 0

    def generate(
        self,
        ids,
        limit=100,
        mtp=False,
        emit=None,
        force=False,
        budget=None,
        prefix_cache=False,
        *,
        stop_when=None,
        guards=True,
        max_repeat_token=None,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        seed=0,
    ):
        if not ids or len(ids) + limit > self.context_length or limit < 1 or min(ids) < 0 or max(ids) >= 262144:
            raise ValueError("context or token range")
        out = []
        sampling = temperature > 0 or repetition_penalty > 1
        step = self.step
        if sampling:
            if not (hasattr(self.lib, "step_sample_nano") and hasattr(self.lib, "prefix_sample_nano")):
                raise SamplingUnavailable("Sampling requires updated libnano.so")

            # Clamp before conversion to C int. Larger limits include every token.
            top_k = min(top_k, 262144)

            def sample_args():
                recent = out[-128:]
                return (temperature, top_p, top_k, repetition_penalty,
                        ints(recent), len(recent), seed, len(out))

            def sampled_step(t, nout):
                if not nout:
                    return self.step(t, 0)
                o, v = self._step_out, self._step_val
                check(self.lib.step_sample_nano(self._tokens(t), len(t), nout, o, v, *sample_args()))
                for row in range(nout):
                    if not math.isfinite(v[row]):
                        raise NonFiniteLogits("non-finite sampled logits")
                return o[:nout]

            step = sampled_step

        self.lib.reserve_nano(len(ids) + limit)
        use_df = mtp and getattr(self, "flash", False)
        if use_df:
            mtp = False
        if mtp and not self.mtp:
            raise ValueError("head missing")
        pipeline = hasattr(self.lib, "pre_nano") and not os.getenv("NATIVE_SERIAL")
        size = len(ids)
        fast = getattr(self, "fast", False)
        cache = (
            prefix_cache and pipeline and not self.flash and (size > 128 or (fast and size >= 16))
        )
        if not cache:
            check(self.lib.reset_nano())
        st = time.perf_counter()
        i = cached = 0
        if size > 8 and pipeline:
            if fast and size >= 16:
                full = size // 16 * 16
                width = full if size <= 64 else 128 if size <= 384 else 256 if size <= 1280 else 512
            else:
                width = 16 if size > 64 else 8
                full = (size - 1) // width * width
            complete = full == size
            i = full
            if i:
                hit = ct.c_int()
                first_id = ints([0]) if complete else None
                prefix = ids + [0] if complete else ids[: i + 1]
                args = (ints(prefix), i, width, int(mtp), ct.byref(hit), int(cache), first_id)
                if complete and sampling:
                    check(self.lib.prefix_sample_nano(*args, self._step_val, *sample_args()))
                    if not math.isfinite(self._step_val[0]):
                        raise NonFiniteLogits("non-finite sampled prefix logits")
                else:
                    check(self.lib.prefix_nano(*args))
                cached = hit.value
                if complete:
                    got = [first_id[0]]
                    draft_tokens = got
        while i < len(ids):
            rem = size - i
            n = 8 if rem >= 8 else 4 if rem >= 4 else 2 if rem >= 2 else 1
            j = i + n
            last = j == len(ids)
            got = step(ids[i:j], int(last))
            if mtp and limit >= 3:
                if last:
                    draft_tokens = ids[i + 1 : j] + got
                else:
                    self.draft(ids[i + 1 : j + 1], False)
            i = j
        first = time.perf_counter()
        acc = tries = 0
        in_think = force_close_think = False
        think_tokens = 0
        repeat_breaker = phrase_recovered = stopped_early = False
        if guards:
            repeat_guard = RepeatTokenGuard(
                max_repeat_token_limit() if max_repeat_token is None else max_repeat_token
            )
            phrase_guard = PhraseLoopGuard(min_repeats=12, min_total_tokens=160)

        def closing():
            return in_think and (
                force_close_think or (budget is not None and think_tokens >= budget)
            )

        def select(tok):
            return 35 if closing() else tok

        def commit(tok):
            nonlocal in_think, think_tokens, force_close_think
            nonlocal repeat_breaker, phrase_recovered, stopped_early
            out.append(tok)
            if tok == 34:
                in_think = True
                think_tokens = 0
            elif tok == 35:
                in_think = force_close_think = False
            elif in_think:
                think_tokens += 1
            if guards:
                repeat_breaker = repeat_guard.observe(tok)
                if phrase_guard.observe(tok):
                    if in_think and not phrase_recovered and len(out) < limit:
                        force_close_think = phrase_recovered = True
                        phrase_guard.reset()
                    else:
                        repeat_breaker = True
            if emit:
                emit(tok)
            if stop_when is not None and stop_when(out):
                stopped_early = True
            if repeat_breaker or stopped_early:
                check(self.lib.reset_nano())
                return False
            return True

        running = commit(got[0])
        while running and len(out) < limit and (force or out[-1] != 2):
            proposals = []
            if use_df and limit - len(out) >= 2:
                want = getattr(self, "width", 1)
                if want not in (1, 3, 7):
                    raise ValueError("width must be 1, 3 or 7")
                k = max(i for i in (1, 3, 7) if i <= want and i < limit - len(out))
                block = ints([0] * k)
                check(self.lib.block_nano(out[-1], k, block))
                proposals = list(block)
            elif mtp and len(out) + 2 <= limit:
                # Prime the head even when the next successor is already known.
                proposal = self.draft(draft_tokens, not closing())
                proposals = [select(proposal)]

            start = len(out)
            tries += len(proposals)
            verified = step([out[-1]] + proposals, len(proposals) + 1)
            # Only committed tokens may influence the next selection, even within
            # one speculative block. Discard rows after the first mismatch.
            for j, candidate in enumerate(verified):
                tok = select(candidate)
                running = commit(tok)
                if j == len(proposals):
                    break
                if tok != proposals[j] or (not force and tok == 2):
                    if running:  # A guard or stop already reset both caches.
                        check(self.lib.keep_nano(j + 1) if use_df else self.lib.undo_nano())
                    break
                acc += 1
                if not running:
                    break
            if mtp:
                draft_tokens = out[start:]
        end = time.perf_counter()
        return out, {
            "prompt": len(ids),
            "cached_tokens": cached,
            "generated": len(out),
            "prompt_s": first - st,
            "gen_s": end - first,
            "pp": len(ids) / (first - st),
            "tg": (len(out) - 1) / max(end - first, 1e-8),
            "accepted": acc,
            "drafts": tries,
            "repeat_breaker": repeat_breaker,
            "phrase_recovered": phrase_recovered,
            "stopped_early": stopped_early,
            "ttft_ms": (first - st) * 1000,
            "draft_n": tries,
            "draft_n_accepted": acc,
        }
