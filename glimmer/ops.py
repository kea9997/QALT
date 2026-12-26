"""QALT INT4 operators. Torch owns buffers, cuBLAS and the CUDA streams."""

import ctypes as C
import math
import struct
from pathlib import Path

import torch

from .guards import NonFiniteLogits

P, I = C.c_void_p, C.c_int
lib = C.CDLL(str(Path(__file__).with_name("kernels.so")))
lib.pack4.argtypes = [P, P, I, I, P]
lib.unpack4.argtypes = [P, P, P, I, I, P]
lib.mm4.argtypes = [P, P, P, P, I, I, I, I, P]
lib.verify4.argtypes = [P] * 5 + [I] * 4 + [P]


def invoke(fn, *args):
    status = fn(
        *(x.data_ptr() if isinstance(x, torch.Tensor) else x for x in args),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"{fn.__name__}: CUDA error {status}")


lib.plane_layout.argtypes = [P] * 3 + [I] * 3 + [P]
lib.plane_to_i8.argtypes = [P] * 4 + [I, I, P]
lib.quant_fp16_to_i8.argtypes = [P] * 3 + [I, I, P]
lib.dequant_i32_to_fp16.argtypes = [P] * 4 + [I, I, P]
lib.swiglu_i32_to_i8.argtypes = [P] * 5 + [I, I, P]
lib.attention_out.argtypes = [P] * 7
lib.plane4.argtypes = [P] * 5 + [I] * 5 + [P]


class Q4:
    def __init__(self, w, offset, scale, precision=0):
        self.n, self.k = w.shape[0], w.shape[1] * 2
        if (
            w.dtype != torch.uint8
            or self.n % 8
            or self.k % 256
            or offset.shape != scale.shape
            or offset.shape != (self.n, self.k // 256)
            or offset.dtype != torch.half
            or scale.dtype != torch.half
            or not w.is_cuda
            or w.device != offset.device
            or w.device != scale.device
        ):
            raise ValueError("Expected fractional INT4 groups of 256")
        self.meta = torch.stack([offset, scale], -1)
        self.cached = None
        self.w = torch.empty_like(w, memory_format=torch.contiguous_format)
        self.bits = precision if self.n % 16 == 0 else 0
        if self.bits:
            invoke(
                lib.plane_layout, w.contiguous(), self.meta, self.w, self.n, self.k, 1
            )
            self.mt = (
                self.meta.reshape(self.n // 16, 16, self.k // 256, 2)
                .transpose(1, 2)
                .contiguous()
            )
            return
        invoke(lib.pack4, w.contiguous(), self.w, self.n, self.k)
        self.warps = 4
        self.fast = True
        self.mt = (
            self.meta.reshape(self.n // 8, 8, self.k // 256, 2)
            .transpose(1, 2)
            .contiguous()
        )

    def dense(self):
        if self.cached is not None:
            return self.cached
        w = torch.empty((self.n, self.k), device=self.w.device, dtype=torch.half)
        if self.bits:
            invoke(lib.plane_layout, self.w, self.meta, w, self.n, self.k, 0)
            return w
        invoke(lib.unpack4, self.w, self.meta, w, self.n, self.k)
        return w

    def to_i8(self, scratch=None):
        """Return row-major weights and FP32 scales. The weights alias scratch."""
        if self.bits != 16:
            raise ValueError("Expected SM86 16-bit plane layout")
        size = self.n * self.k
        if scratch is None:
            scratch = self.w.new_empty(size, dtype=torch.int8)
        if (
            scratch.dtype != torch.int8
            or scratch.device != self.w.device
            or not scratch.is_contiguous()
            or scratch.numel() < size
            or scratch.data_ptr() % 8
        ):
            raise ValueError("Invalid INT8 weight scratch")
        out = scratch.view(-1)[:size].view(self.n, self.k)
        scale = self.w.new_empty(self.n, dtype=torch.float32)
        invoke(lib.plane_to_i8, self.w, self.meta, out, scale, self.n, self.k)
        return out, scale

    def attention(self, z, a):
        if self.bits != 16 or len(z) != 16:
            return self(gate(z, a))
        if (
            (self.n, self.k) != (6656, 4096)
            or z.shape != (16, 8704)
            or a.shape != (16, 32, 128)
            or z.dtype != torch.float16
            or a.dtype != torch.float16
            or z.device != self.w.device
            or a.device != z.device
            or not z.is_contiguous()
            or not a.is_contiguous()
        ):
            raise ValueError("Unexpected attention projection input")
        y = z.new_empty((16, 6656))
        tmp = z.new_empty(16 * 4224)
        invoke(lib.attention_out, self.w, self.mt, z, a, y, tmp)
        return y

    def swiglu(self, x):
        if self.bits and len(x) <= 16:
            return self(x, True)
        return gate(self(x))

    def __call__(self, x, fused=False):
        if (
            x.ndim != 2
            or x.shape[1] != self.k
            or x.dtype != torch.half
            or x.device != self.w.device
            or len(x) == 0
        ):
            raise ValueError("invalid Q4 input")
        if self.bits and len(x) <= 16:
            y = x.new_empty((len(x), self.n // 2 if fused else self.n))
            tmp = x.new_empty(self.k // 256 * 4224)
            invoke(
                lib.plane4,
                self.w,
                self.mt,
                x.contiguous(),
                y,
                tmp,
                self.n,
                self.k,
                len(x),
                int(fused),
                self.bits,
            )
            return y
        if fused:
            raise ValueError("Invalid fused projection")
        if self.bits or len(x) > 32:
            return x @ self.dense().T
        y = x.new_empty((len(x), self.n))
        if self.fast and 2 <= len(x) <= 16:
            tmp = x.new_empty((16, self.k))
            invoke(
                lib.verify4,
                self.w,
                self.mt,
                x.contiguous(),
                y,
                tmp,
                len(x),
                self.n,
                self.k,
                self.warps,
            )
            return y
        invoke(
            lib.mm4,
            self.w,
            self.meta,
            x.contiguous(),
            y,
            len(x),
            self.n,
            self.k,
            self.warps,
        )
        return y


def quant_i8(x):
    m, k = x.shape
    if not x.is_cuda or x.dtype != torch.half or not m or not k or k % 256:
        raise ValueError("Expected CUDA FP16 rows in groups of 256")
    x = x.contiguous()
    if x.data_ptr() % 16:
        x = x.clone()
    out = x.new_empty((m, k), dtype=torch.int8)
    scale = x.new_empty(m, dtype=torch.float32)
    invoke(lib.quant_fp16_to_i8, x, out, scale, m, k)
    return out, scale


def int8_mm(a, w):
    """Multiply contiguous INT8 activations by row-major weights transposed."""
    m, k = a.shape
    if (
        m < 64
        or k % 8
        or w.ndim != 2
        or w.shape[0] % 8
        or w.shape[1] != k
        or not a.is_contiguous()
        or not w.is_contiguous()
        or a.dtype != torch.int8
        or w.dtype != torch.int8
    ):
        raise ValueError("Invalid INT8 prefill matrices")
    if m % 8:
        a = torch.nn.functional.pad(a, (0, 0, 0, (-m) % 8))
    return torch._int_mm(a, w.T)[:m]


def _check_accumulator(y, xs, ws):
    m, n = y.shape
    if (
        not y.is_cuda
        or y.dtype != torch.int32
        or not m
        or not n
        or n % 8
        or xs.shape != (m,)
        or ws.shape != (n,)
        or xs.dtype != torch.float32
        or ws.dtype != torch.float32
        or xs.device != y.device
        or ws.device != y.device
        or not (y.is_contiguous() and xs.is_contiguous() and ws.is_contiguous())
        or y.data_ptr() % 16
        or ws.data_ptr() % 16
    ):
        raise ValueError("Invalid INT32 accumulator or row scales")
    return m, n


def dequant_i32(y, x_scale, w_scale):
    m, n = _check_accumulator(y, x_scale, w_scale)
    out = y.new_empty((m, n), dtype=torch.half)
    invoke(lib.dequant_i32_to_fp16, y, x_scale, w_scale, out, m, n)
    return out


def swiglu_i32_to_i8(gu, x_scale, w_scale):
    m, n = _check_accumulator(gu, x_scale, w_scale)
    hidden = n // 2
    if hidden % 256:
        raise ValueError("Expected SwiGLU width in groups of 256")
    out = gu.new_empty((m, hidden), dtype=torch.int8)
    scale = gu.new_empty(m, dtype=torch.float32)
    invoke(lib.swiglu_i32_to_i8, gu, x_scale, w_scale, out, scale, m, hidden)
    return out, scale


lib.postnorm.argtypes = [P] * 5 + [I, P]
lib.kv.argtypes = [P] * 6 + [I, I, I, P]
lib.gather_local_kv.argtypes = [P] * 4 + [I, I, I, P]
lib.gather_local_kv_graph.argtypes = [P] * 5 + [I, I, P]
lib.sample_logits_fp16.argtypes = [P, I, I, P, I, P, P, P, P]
lib.mulgate.argtypes = [P] * 3 + [I, I, P]


class SampleBuffers:
    """G16 Sampler inputs shared across graph shapes on the target device."""

    def __init__(self, dev):
        self.host = torch.empty(8 + 128, dtype=torch.int32, pin_memory=True)
        self.words = self.host.numpy()
        self.cfg = torch.empty_like(self.host, device=dev)
        self.recent = self.cfg[8:]

    def prepare(self, sampling, recent):
        k = sampling.top_k
        temp, p, rp = sampling.temperature, sampling.top_p, sampling.repetition_penalty
        if not (
            1 <= k <= 256 and 0 < temp < math.inf and 0 <= p <= 1 and 0 < rp < math.inf
        ):
            raise ValueError("Invalid GPU sampler parameters")
        n = min(len(recent), 128) if rp > 1 else 0
        struct.pack_into(
            "=QIIfffI",
            self.words,
            0,
            sampling.gpu_seed,
            sampling.next_step(),
            k,
            temp,
            p,
            rp,
            n,
        )
        if n:
            self.words[8 : 8 + n] = recent[-n:]
        self.cfg[: 8 + n].copy_(self.host[: 8 + n], non_blocking=True)

    def __call__(self, scores):
        rows = len(scores)
        if (
            scores.shape != (rows, 202048)
            or scores.dtype != torch.half
            or scores.device != self.cfg.device
            or not scores.is_contiguous()
            or not 1 <= rows <= 16
        ):
            raise ValueError("Expected 1..16 contiguous FP16 target rows")
        result = scores.new_empty((2, rows), dtype=torch.int32)
        invoke(
            lib.sample_logits_fp16,
            scores,
            rows,
            202048,
            self.recent,
            128,
            self.cfg,
            result[0],
            result[1],
        )
        return result, scores

    @staticmethod
    def finish(sampled, sampling, recent):
        # One small transfer for both IDs and flags, outside graph capture.
        result, scores = sampled
        ids, flags = result.cpu()
        status = flags.tolist()
        if any(f & 1 for f in status):
            raise NonFiniteLogits("GPU sampler detected non-finite logits")
        for row, flag in enumerate(status):
            if flag & 2:
                ids[row] = sampling.select(
                    scores[row].float().cpu().numpy(), recent[-128:]
                )
        return ids


def rms(x, weight=None):
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1.0e-5)
    return x if weight is None else x * weight


def norm(x, res, post, pre):
    y = torch.empty_like(x)
    invoke(lib.postnorm, x, res, post, pre, y, len(x))
    return y


def gate(x, v=None):
    ff = v is None
    y = x.new_empty((len(x), 19968 if ff else 4096))
    invoke(lib.mulgate, x, None if ff else v, y, len(x), int(ff))
    return y


def flash(q, k, v, cq, ck, window, causal=True):
    return torch.ops.aten._flash_attention_forward(
        q,
        k,
        v,
        cq,
        ck,
        len(q),
        len(k),
        0.0,
        causal,
        False,
        window_size_left=window - 1 if window else -1,
        window_size_right=0 if causal else -1,
    )[0]


lib.resume_pre.argtypes = [P, P, P, I, P]


def resume(r, scale):
    if (
        not r.is_cuda
        or r.device != scale.device
        or r.ndim != 2
        or r.shape[1] != 6656
        or scale.shape != (6656,)
        or r.dtype != torch.float32
        or scale.dtype != torch.float32
        or not r.is_contiguous()
        or not scale.is_contiguous()
    ):
        raise ValueError("Expected contiguous FP32 residuals and scale on one GPU")
    out = torch.empty_like(r, dtype=torch.half)
    invoke(lib.resume_pre, r, scale, out, len(r))
    return out
