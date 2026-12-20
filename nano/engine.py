"""Single-user QALT Nano reader and exact-greedy speculative loop."""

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
    from gguf_index import directory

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
    if err:
        raise RuntimeError(err.decode())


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
                raise ValueError("non-finite argmax")
        return o[:nout]

    def draft(self, t, logits):
        o = self._draft_out
        check(self.lib.draft_nano(self._tokens(t), len(t), o, int(logits)))
        return o[0] if logits else 0

    def generate(
        self, ids, limit=100, mtp=False, emit=None, force=False, budget=None, prefix_cache=False
    ):
        if not ids or len(ids) + limit > self.context_length or limit < 1 or min(ids) < 0 or max(ids) >= 262144:
            raise ValueError("context or token range")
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
                check(
                    self.lib.prefix_nano(
                        ints(prefix), i, width, int(mtp), ct.byref(hit), int(cache), first_id
                    )
                )
                cached = hit.value
                if complete:
                    got = [first_id[0]]
                    if mtp and limit >= 3 and (force or got[0] != 2):
                        proposal = self.draft(got, True)
        while i < len(ids):
            rem = size - i
            n = 8 if rem >= 8 else 4 if rem >= 4 else 2 if rem >= 2 else 1
            j = i + n
            last = j == len(ids)
            got = self.step(ids[i:j], int(last))
            if mtp and limit >= 3 and (not last or force or got[0] != 2):
                proposal = self.draft(ids[i + 1 : j + 1] + got, last)
            i = j
        first = time.perf_counter()
        out = got
        acc = tries = 0
        if emit:
            emit(out[0])

        # Token 35 is the standard end of the optional reasoning segment.
        # Apply the same budget at the same token position in both modes.
        def select(tok, offset=0):
            if (
                budget is not None
                and out[0] == 34
                and len(out) + offset == budget + 1
                and 35 not in out
            ):
                return 35
            return tok

        while len(out) < limit and (force or out[-1] != 2):
            if use_df and limit - len(out) >= 2:
                want = getattr(self, "width", 1)
                if want not in (1, 3, 7):
                    raise ValueError("width must be 1, 3 or 7")
                k = max(i for i in (1, 3, 7) if i <= want and i < limit - len(out))
                proposal = ints([0] * k)
                check(self.lib.block_nano(out[-1], k, proposal))
                verified = self.step([out[-1]] + list(proposal), k + 1)
                new = []
                tries += k
                for j, y in enumerate(verified):
                    if 35 not in new:
                        y = select(y, j)
                    new.append(y)
                    if j == k or y != proposal[j] or (not force and y == 2):
                        break
                    acc += 1
                if len(new) < k + 1:
                    check(self.lib.keep_nano(len(new)))
            elif mtp and len(out) + 2 <= limit:
                y, z = self.step([out[-1], proposal], 2)
                tries += 1
                y = select(y)
                if y != 35:
                    z = select(z, 1)
                if y == proposal and (force or y != 2):
                    new = [y, z]
                    acc += 1
                else:
                    check(self.lib.undo_nano())
                    new = [y]
                if len(out) + len(new) + 1 < limit and (force or new[-1] != 2):
                    # At the forced reasoning boundary the next token is known.
                    # Advance MTP KV but leave the full verification step intact.
                    closing = (
                        budget is not None and out[0] == 34
                        and len(out) + len(new) == budget + 1
                        and 35 not in new and 35 not in out
                    )
                    proposal = self.draft(new, not closing)
                    if closing:
                        proposal = 35
            else:
                new = [select(self.step([out[-1]], 1)[0])]
            out += new
            if emit:
                for x in new:
                    emit(x)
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
        }
