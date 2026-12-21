"""QALT INT4 operators. Torch owns buffers, cuBLAS and the CUDA streams."""

import ctypes as C
from pathlib import Path

import torch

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


lib.postnorm.argtypes = [P] * 5 + [I, P]
lib.kv.argtypes = [P] * 6 + [I, I, P]
lib.mulgate.argtypes = [P] * 3 + [I, I, P]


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
