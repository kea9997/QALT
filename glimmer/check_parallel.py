"""Run in a fresh process on two free SM86 devices. No weights required."""

from types import SimpleNamespace

import torch

from .ops import Q4, gate
from .share import Bridge, TapTransfer, Work
from .vocabulary import Vocab


@torch.inference_mode()
def check_ffn(extra=0):
    for d in (0, 1):
        peer = 1 - d
        with torch.cuda.device(d):

            def op(n, k, d=d):
                w = torch.randint(0, 256, (n, k // 2), device=d, dtype=torch.uint8)
                z = torch.randn(n, k // 256, dtype=torch.half, device=d) - 8
                s = torch.rand_like(z) * 0.002
                return Q4(w, z, s, 16)

            layer = SimpleNamespace(gu=op(39936, 6656), down=op(6656, 19968))
            w = Work(layer, Bridge(d, peer, extra))
            st = torch.cuda.Stream(device=d)

            def ref(x, layer=layer):
                return layer.down(layer.gu.swiglu(x))

            x = torch.randn(16, 6656, device=d, dtype=torch.half)
            torch.cuda.synchronize(peer)
            torch.cuda.synchronize(d)
            with torch.cuda.stream(st):
                for i in range(6):
                    x.normal_()
                    z = w(layer, x)
                    assert torch.equal(ref(x), z), (
                        (ref(x) != z).sum(),
                        (ref(x) - z).abs().max(),
                    )
            st.synchronize()
            print("eager exact", d)

            def split(x, w=w, layer=layer):
                return w(layer, x)

            for fn in (ref, split):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=st):
                    out = fn(x)
                torch.cuda.empty_cache()
                for i in range(5):
                    x.normal_()
                    g.replay()
                    assert torch.equal(out, ref(x))
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record()
                for j in range(500):
                    g.replay()
                b.record()
                b.synchronize()
                print("graph exact", d, round(a.elapsed_time(b) * 2, 2), "us")


@torch.inference_mode()
def check_heads():
    def head(d):
        with torch.cuda.device(d):
            w = torch.randint(0, 256, (202048, 3328), device=d, dtype=torch.uint8)
            z = torch.randn(202048, 26, device=d, dtype=torch.half) - 8
            s = torch.rand_like(z) * 0.004
            return Q4(w, z, s, 16)

    first = head(0)
    second = head(1)
    second.w.copy_(first.w)
    second.mt.copy_(first.mt)
    for d, q, r, k, rows in ((0, first, second, 16, 15), (1, second, first, 1, 16)):
        with torch.cuda.device(d):
            v = Vocab(q, r, k, rows)
            x = torch.randn(rows, 6656, device=d, dtype=torch.half)
            st = torch.cuda.Stream(device=d)
            st.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st):
                for i in range(3):
                    v(x)
            st.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=st):
                out = v(x)
            torch.cuda.empty_cache()
            for i in range(16):
                x.normal_()
                g.replay()
                ref = q(x)
                if k == 1:
                    assert torch.equal(ref.argmax(1), out)
                else:
                    assert torch.equal(ref.topk(16, 1).values, out[0])
                    assert torch.equal(ref.gather(1, out[1]), out[0])
            print("exact", d, k)


@torch.inference_mode()
def check_overlap():
    for d in [1, 0]:
        with torch.cuda.device(d):
            torch.manual_seed(393)
            n, k = 6656, 4096
            w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=d)
            z = torch.randn(n, k // 256, dtype=torch.half, device=d) - 8
            q = Q4(w, z, torch.rand_like(z) * 0.002, 16)
            for i in range(10):
                x = torch.randn(16, 8704, dtype=torch.half, device=d)
                v = torch.randn(16, 32, 128, dtype=torch.half, device=d)
                assert torch.equal(q.attention(x, v), q(gate(x, v)))
            print("fusion exact", d)
            s = torch.cuda.Stream(device=d)
            op = TapTransfer(d, 1 - d)
            v = torch.randn(16, 6656, dtype=torch.float32, device=d)

            def relay(op=op, v=v):
                dest = op.start(v)
                torch.cuda.current_stream().wait_event(op.done)
                return dest, v + 1

            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                relay()
            s.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                dest, _y = relay()
            torch.cuda.empty_cache()
            for i in range(30):
                v.normal_()
                g.replay()
                torch.cuda.synchronize(d)
                assert torch.equal(dest.to(d), v.half())
            print("transfer exact", d)


if __name__ == "__main__":
    torch.manual_seed(19)
    for extra in [0, 2, 16]:
        check_ffn(extra)
    check_heads()
    check_overlap()
