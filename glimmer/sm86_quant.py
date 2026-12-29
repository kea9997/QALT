"""Optional SM86 global KV codec. Current query rows stay FP16 for attention."""

import triton
import triton.language as tl


# Prompt lengths vary on every request. Keep one binary across lengths.
@triton.jit(do_not_specialize=["N"])
def _transfer(K, V, A, B, AS, BS, Pos, N, R: tl.constexpr):
    start = tl.load(Pos) * 2
    tile = tl.program_id(0)
    plane = tl.program_id(1)
    data = K if plane == 0 else V
    packed = A if plane == 0 else B
    scales = AS if plane == 0 else BS
    lane = tl.arange(0, R)
    col = tl.arange(0, 128)
    groups = tl.arange(0, 4)
    if tile < tl.cdiv(N, R):
        row = start + tile * R + lane
        valid = row < start + N
        x = tl.load(data + row[:, None] * 128 + col[None, :], valid[:, None], 0.0).to(
            tl.float32
        )
        values = tl.reshape(x, (R * 4, 32))
        scale = tl.maximum(tl.max(tl.abs(values), 1) / 127.0, 5.960464477539063e-8).to(
            tl.float16
        )
        ratio = values / scale.to(tl.float32)[:, None]
        q = tl.maximum(
            -127.0, tl.minimum(127.0, ratio + tl.where(ratio < 0.0, -0.5, 0.5))
        )
        tl.store(
            packed + row[:, None] * 136 + col[None, :],
            tl.reshape(q.to(tl.int8), (R, 128)),
            valid[:, None],
        )
        tl.store(
            scales + row[:, None] * 68 + 64 + groups[None, :],
            tl.reshape(scale, (R, 4)),
            valid[:, None],
        )
    else:
        offset = (tile - tl.cdiv(N, R)) * R
        if offset < start:
            row = offset + lane
            valid = row < start
            q = tl.load(
                packed + row[:, None] * 136 + col[None, :], valid[:, None], 0
            ).to(tl.float32)
            scale = tl.load(
                scales + row[:, None] * 68 + 64 + groups[None, :], valid[:, None], 0.0
            ).to(tl.float32)
            x = tl.reshape(q, (R * 4, 32)) * tl.reshape(scale, (R * 4, 1))
            tl.store(
                data + row[:, None] * 128 + col[None, :],
                tl.reshape(x, (R, 128)),
                valid[:, None],
            )


def transfer(layer, pos, n, end):
    import torch

    a, b = layer.k, layer.v
    k, v = layer.kv_scratch.unbind()
    rows = 16
    prefix = layer.cap if end is None else end - n
    grid = (triton.cdiv(2 * n, rows) + triton.cdiv(2 * prefix, rows), 2)
    _transfer[grid](
        k, v, a, b, a.view(torch.half), b.view(torch.half), pos, 2 * n, rows
    )
