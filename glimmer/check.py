import torch

from .draft import Conv, pack, rotate
from .ops import Q4, flash, norm, resume
from .tree import branch, packed


def check_boundary_and_conv(d):
    with torch.cuda.device(d):
        torch.manual_seed(9)
        c = object.__new__(Conv)
        c.base = torch.randn(4, 6656, device=d)
        for i in range(12):
            proj = torch.randn(16, 1664, device=d, dtype=torch.half)
            u = proj.float().view(16, 2, 2, 416, 1) + c.base.view(1, 2, 2, 416, 16)
            x = torch.randn(16, 6656, device=d, dtype=torch.half)
            for side in (0, 1):
                y = x.float() * u[:, side, 0].reshape(16, 6656)
                y[1:] += x[:-1].float() * u[1:, side, 1].reshape(15, 6656)
                assert torch.equal(c.mix(x, proj, side), y.half())
            r = torch.randn(16, 6656, device=d)
            s = torch.randn(6656, device=d)
            out = norm(x, r, s, s)
            assert torch.equal(out, resume(r, s))
        c.base.zero_()
        proj.zero_()
        x.fill_(2048)
        proj[:, 832:1248] = 64
        proj[::2, 832:1248] = -64
        wide = c.mix(x, proj, 1)
        assert wide.dtype == torch.float32
        assert (wide[::2] == -131072).all() and (wide[1::2] == 131072).all()
        print("causal_pair and resume exact", d)


def check_draft_store():
    torch.manual_seed(8)
    for d in [1, 0]:
        with torch.cuda.device(d):
            for n in [1, 7, 16, 199, 2048]:
                for commit in [True, False]:
                    if not commit and n != 16:
                        continue
                    raw = torch.randn(
                        (n, 5, 2, 8, 128) if commit else (n, 48, 128),
                        device=d,
                        dtype=torch.half,
                    )
                    idx = torch.randperm(n + 18, device=d)[:n]
                    table = torch.randn(n, 64, 2, device=d)
                    w = torch.randn(40, 128, device=d)
                    shape = (2, n + 18, 8, 128)
                    cache = raw.new_zeros((5, *shape) if commit else shape)
                    ref = torch.zeros_like(cache)
                    q = pack(raw, idx, table, w, cache)
                    if commit:
                        for j in range(5):
                            ref[j, 0].index_copy_(
                                0,
                                idx,
                                rotate(raw[:, j, 0], w[j * 8 : j * 8 + 8], table),
                            )
                            ref[j, 1].index_copy_(0, idx, raw[:, j, 1])
                    else:
                        assert torch.equal(q, rotate(raw[:, :32], w[:32], table)), (
                            "query"
                        )
                        ref[0].index_copy_(0, idx, rotate(raw[:, 32:40], w[32:], table))
                        ref[1].index_copy_(0, idx, raw[:, 40:])
                    assert torch.equal(ref, cache), (
                        commit,
                        n,
                        int((ref != cache).sum()),
                    )
            print("draft pack exact", d)


def test():
    check_draft_store()
    torch.manual_seed(321)
    for dev in (0, 1):
        with torch.cuda.device(dev):
            check_boundary_and_conv(dev)
            n, k = 256, 6656
            w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=dev)
            z = torch.randn(n, k // 256, device=dev, dtype=torch.half) - 8
            s = torch.rand_like(z) * 0.01
            q = Q4(w, z, s)
            ref = torch.stack([w & 15, w >> 4], -1).reshape(n, -1, 256)
            ref = ((ref + z[:, :, None]) * s[:, :, None]).reshape(n, k)
            assert torch.equal(q.dense(), ref)
            for a in (1, 2, 7, 16, 19, 32, 33):
                x = torch.randn(a, k, device=dev, dtype=torch.half)
                for nw in (2, 4, 8):
                    q.warps = nw
                    for fast in (False, True):
                        q.fast = fast
                        torch.testing.assert_close(
                            q(x), x @ ref.T, rtol=0.002, atol=0.003
                        )
            print("INT4", dev, "PASS")
            # Uneven lengths and a local window crossing a chunk boundary.
            for m, n in [(1, 64), (16, 53), (2371, 2371)]:
                q = torch.randn(m, 32, 128, device=dev, dtype=torch.half)
                k = torch.randn(4096, 2, 128, device=dev, dtype=torch.half)
                v = torch.randn_like(k)
                a = torch.tensor([0, m], device=dev, dtype=torch.int32)
                b = torch.tensor([0, n], device=dev, dtype=torch.int32)
                out = flash(q, k, v, a, b, 2048)
                for i in (0, m - 1):
                    stop = n - m + i + 1
                    region = slice(max(0, stop - 2048), stop)
                    scores = torch.einsum(
                        "hd,nhd->hn",
                        q[i].float(),
                        k[region].repeat_interleave(16, 1).float(),
                    )
                    ref = torch.einsum(
                        "hn,nhd->hd",
                        (scores / 128**0.5).softmax(-1),
                        v[region].repeat_interleave(16, 1).float(),
                    )
                    torch.testing.assert_close(
                        out[i].float(), ref, atol=0.002, rtol=0.003
                    )
            print("Attention", dev, "PASS")

    check_planes()
    check_tree()


def check_planes():
    torch.manual_seed(13)
    for d in (0, 1):
        with torch.cuda.device(d):
            for n, k in ((256, 6656), (96, 19968), (256, 4096), (256, 33280)):
                w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=d)
                z = torch.randn(n, k // 256, device=d, dtype=torch.half) - 8
                s = torch.rand_like(z) * 0.005
                q = Q4(w, z, s, 16)
                ref = torch.stack([w & 15, w >> 4], -1).reshape(n, -1, 256)
                fp = ((ref + z.float()[:, :, None]) * s.float()[:, :, None]).reshape(
                    n, k
                )
                assert torch.equal(
                    q.dense(), ((ref + z[:, :, None]) * s[:, :, None]).reshape(n, k)
                )
                for m in [1, 7, 15, 16]:
                    x = torch.randn(m, k, device=d, dtype=torch.half)
                    r = x.float() @ fp.T
                    out = q(x)
                    torch.testing.assert_close(out.float(), r, atol=0.001, rtol=0.001)
                    gu, up = r.chunk(2, dim=-1)
                    torch.testing.assert_close(
                        q.swiglu(x).float(),
                        torch.nn.functional.silu(gu) * up,
                        rtol=0.002,
                        atol=0.002,
                    )
                print("U4 PASS", d, n, k)


def check_tree():
    import random

    r = random.Random(352)
    torch.manual_seed(23)
    for d in [0, 1]:
        with torch.cuda.device(d):
            for n in [16, 164, 2043, 2050, 4096, 11003]:
                q = torch.randn(16, 32, 128, device=d, dtype=torch.half)
                k = torch.randn(131072, 2, 128, device=d, dtype=torch.half)
                v = torch.randn_like(k)
                ck = torch.tensor([0, n], device=d, dtype=torch.int32)
                _, info, _ = branch(
                    [list(range(16))] * 15,
                    [
                        [[r.gauss(0, 2) for _ in range(16)] for _ in range(16)]
                        for _ in range(15)
                    ],
                    19,
                )
                for window in (0, 2048):
                    a = packed(
                        q,
                        k,
                        v,
                        ck[1:],
                        torch.tensor(info, device=d, dtype=torch.int32),
                        window,
                        n + 128,
                    )
                    for i in [0, 3, 9, 15]:
                        rows = list(
                            range(max(0, n + info[i] + 1 - window) if window else 0, n)
                        ) + [n + j for j in range(16) if info[i + 16] >> j & 1]
                        idx = torch.tensor(rows, device=d)
                        scores = torch.einsum(
                            "hd,nhd->hn",
                            q[i].float(),
                            k[idx].repeat_interleave(16, 1).float(),
                        )
                        ref = torch.einsum(
                            "hn,nhd->hd",
                            (scores / 128**0.5).softmax(-1),
                            v[idx].repeat_interleave(16, 1).float(),
                        )
                        torch.testing.assert_close(
                            a[i].float(), ref, atol=0.0015, rtol=0.003
                        )
                print("tree attention pass", d, n)


if __name__ == "__main__":
    test()
