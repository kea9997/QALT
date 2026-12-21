import torch

from .ops import Q4, flash


def test():
    torch.manual_seed(321)
    for dev in (0, 1):
        with torch.cuda.device(dev):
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


if __name__ == "__main__":
    test()
