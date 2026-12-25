"""CUDA 13 cuBLASLt TN GEMMs on the original NVFP4 planes."""

import ctypes as C
import sys
from collections import OrderedDict
from pathlib import Path

from .sm120 import I, P, Z, check

FP4, BF16, FP32, COMPUTE32 = 33, 14, 0, 68
TRANSA, A_SCALE, B_SCALE, A_MODE, B_MODE = 3, 17, 18, 31, 32
VEC16_UE4M3 = 1
MAX_BF16_PLANS = 32


class Result(C.Structure):
    _fields_ = [
        ("algorithm", C.c_uint64 * 8),
        ("workspace", Z),
        ("status", I),
        ("waves", C.c_float),
        ("reserved", I * 4),
    ]


class Lt:
    def __init__(self, g):
        self.g = g
        if sys.platform == "win32":
            root = Path(sys.prefix) / "Lib/site-packages/nvidia/cu13/bin/x86_64"
            lib = C.WinDLL(str(root / "cublasLt64_13.dll"))
        else:
            lib = C.CDLL("libcublasLt.so.13")
        self.lib = lib
        self.handle = P()
        self.pref = P()
        self.shapes = {}
        self.layouts = {}
        self.bf16_shapes = OrderedDict()
        self.size = 32 << 20
        self.workspace = g.alloc(self.size)
        self.zero = C.c_float(0)
        self.one = C.c_float(1)
        check(lib.cublasLtCreate(C.byref(self.handle)), "LtCreate")
        check(lib.cublasLtMatmulPreferenceCreate(C.byref(self.pref)), "LtPreference")
        check(
            lib.cublasLtMatmulPreferenceSetAttribute(
                self.pref, 1, C.byref(Z(self.size)), Z(8)
            ),
            "LtWorkspace",
        )

    def layout(self, kind, r, c):
        key = kind, r, c
        if key not in self.layouts:
            obj = P()
            check(
                self.lib.cublasLtMatrixLayoutCreate(
                    C.byref(obj), kind, Z(r), Z(c), Z(r)
                ),
                "LtLayout",
            )
            self.layouts[key] = obj
        return self.layouts[key]

    def attr(self, op, key, value):
        check(
            self.lib.cublasLtMatmulDescSetAttribute(
                op, key, C.byref(value), Z(C.sizeof(value))
            ),
            "LtAttribute",
        )

    def plan(self, n, m, k, ws, xs):
        key = (n, m, k)
        if key not in self.shapes:
            op = P()
            lib = self.lib
            check(lib.cublasLtMatmulDescCreate(C.byref(op), COMPUTE32, FP32), "LtDesc")
            self.attr(op, TRANSA, I(1))
            self.attr(op, A_MODE, I(VEC16_UE4M3))
            self.attr(op, B_MODE, I(VEC16_UE4M3))
            self.attr(op, A_SCALE, ws)
            self.attr(op, B_SCALE, xs)
            a, b, d = (
                self.layout(FP4, k, n),
                self.layout(FP4, k, m),
                self.layout(BF16, n, m),
            )
            results = (Result * 12)()
            count = I()
            check(
                lib.cublasLtMatmulAlgoGetHeuristic(
                    self.handle, op, a, b, d, d, self.pref, 12, results, C.byref(count)
                ),
                "LtHeuristic",
            )
            algos = [results[i] for i in range(count.value) if results[i].status == 0]
            if not algos:
                raise RuntimeError(f"No NVFP4 algorithm for {key}")
            self.shapes[key] = op, a, b, d, algos
        return self.shapes[key]

    def run(self, n, m, k, w, ws, x, xs, out, alpha, index=0):
        op, a, b, d, algos = self.plan(n, m, k, ws, xs)
        self.attr(op, A_SCALE, ws)
        self.attr(op, B_SCALE, xs)
        check(
            self.lib.cublasLtMatmul(
                self.handle,
                op,
                C.byref(alpha),
                w,
                a,
                x,
                b,
                C.byref(self.zero),
                out,
                d,
                out,
                d,
                C.byref(algos[index]),
                self.workspace,
                Z(self.size),
                self.g.stream,
            ),
            "LtMatmul",
        )

    def _make_layout(self, kind, r, c):
        obj = P()
        check(
            self.lib.cublasLtMatrixLayoutCreate(C.byref(obj), kind, Z(r), Z(c), Z(r)),
            "LtLayout",
        )
        return obj

    def _destroy_bf16_plan(self, entry):
        op, a, b, d, _ = entry
        self.lib.cublasLtMatrixLayoutDestroy(a)
        self.lib.cublasLtMatrixLayoutDestroy(b)
        self.lib.cublasLtMatrixLayoutDestroy(d)
        self.lib.cublasLtMatmulDescDestroy(op)

    def plan_bf16(self, n, m, k):
        key = (n, m, k)
        if key in self.bf16_shapes:
            self.bf16_shapes.move_to_end(key)
            return self.bf16_shapes[key]
        while len(self.bf16_shapes) >= MAX_BF16_PLANS:
            _, evicted = self.bf16_shapes.popitem(last=False)
            self._destroy_bf16_plan(evicted)
        op = P()
        lib = self.lib
        check(lib.cublasLtMatmulDescCreate(C.byref(op), COMPUTE32, FP32), "LtDesc")
        self.attr(op, TRANSA, I(1))
        a = self._make_layout(BF16, k, n)
        b = self._make_layout(BF16, k, m)
        d = self._make_layout(BF16, n, m)
        results = (Result * 12)()
        count = I()
        check(
            lib.cublasLtMatmulAlgoGetHeuristic(
                self.handle, op, a, b, d, d, self.pref, 12, results, C.byref(count)
            ),
            "LtBf16Heuristic",
        )
        algos = [results[i] for i in range(count.value) if results[i].status == 0]
        if not algos:
            self._destroy_bf16_plan((op, a, b, d, ()))
            raise RuntimeError(f"No BF16 algorithm for {key}")
        entry = (op, a, b, d, algos)
        self.bf16_shapes[key] = entry
        return entry

    def run_bf16(self, n, m, k, w, x, out, index=0):
        """Row-major out[m, n] = x[m, k] @ w[n, k].T via column-major cuBLASLt."""
        op, a, b, d, algos = self.plan_bf16(n, m, k)
        check(
            self.lib.cublasLtMatmul(
                self.handle,
                op,
                C.byref(self.one),
                w,
                a,
                x,
                b,
                C.byref(self.zero),
                out,
                d,
                out,
                d,
                C.byref(algos[index]),
                self.workspace,
                Z(self.size),
                self.g.stream,
            ),
            "LtBf16Matmul",
        )

    def close(self):
        for entry in self.bf16_shapes.values():
            self._destroy_bf16_plan(entry)
        self.bf16_shapes.clear()
        for op, *_ in self.shapes.values():
            self.lib.cublasLtMatmulDescDestroy(op)
        for obj in self.layouts.values():
            self.lib.cublasLtMatrixLayoutDestroy(obj)
        self.lib.cublasLtMatmulPreferenceDestroy(self.pref)
        self.lib.cublasLtDestroy(self.handle)
