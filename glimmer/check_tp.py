"""Run on two idle SM86 cards. Check the two directions and graph replay."""

from types import SimpleNamespace

import torch

from .ops import Q4
from .tp import configure


@torch.inference_mode()
def test():
    torch.manual_seed(319)
    stages = []
    for d in (1, 0):
        with torch.cuda.device(d):

            def op(n, k, d=d):
                w = torch.randint(0, 256, (n, k // 2), device=d, dtype=torch.uint8)
                z = torch.randn(n, k // 256, device=d, dtype=torch.half) - 8
                return Q4(w, z, torch.rand_like(z) * 0.002, 16)

            layer = SimpleNamespace(
                qkvg=op(8704, 6656),
                out=op(6656, 4096),
                gu=op(39936, 6656),
                down=op(6656, 19968),
            )
            stages.append(SimpleNamespace(dev=d, layers=[layer]))
    for mode, g in [
        ("full", 1),
        ("full", 4),
        ("full", 5),
        ("full", 8),
        ("overlap", 1),
        ("overlap", 12),
        ("full", 19),
        ("overlap", 20),
        ("full", 20),
        ("ffn", 8),
    ]:
        configure(stages, mode, g, 2)
        for s in stages:
            with torch.cuda.device(s.dev):
                l = s.layers[0]
                x = torch.randn(16, 6656, device=s.dev, dtype=torch.half)
                a = x.new_empty(16, 32, 128).normal_()

                def call(x=x, a=a, l=l):
                    if l.tp is None:
                        return None, None, l.parallel(l, x)
                    z = l.tp.project(x)
                    y = l.tp.finish(l, z, a)
                    return z, y, l.parallel(l, x)

                for d in (1, 0):
                    torch.cuda.synchronize(d)
                st = torch.cuda.Stream(device=s.dev)
                with torch.cuda.stream(st):
                    for _ in range(3):
                        call()
                st.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=st):
                    z, y, f = call()
                torch.cuda.empty_cache()
                for _ in range(12):
                    x.normal_()
                    a.normal_()
                    graph.replay()
                    if l.tp is not None:
                        ref = l.qkvg(x)
                        assert torch.equal(z, ref), ("QKVG", s.dev, g)
                        assert torch.equal(y, l.out.attention(ref, a)), ("O", s.dev, g)
                    assert torch.equal(f, l.down(l.gu.swiglu(x))), ("MLP", s.dev, g)
                print("exact", s.dev, mode, g)


if __name__ == "__main__":
    test()
