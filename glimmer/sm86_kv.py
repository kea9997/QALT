"""Per-request sizing for single-GPU SM86. No allocations inside CUDA graphs."""

import os

UNIT = 16384
RESERVE = 512 << 20
ROW = 136  # 128 signed bytes and four binary16 scales per KV head


def mode():
    value = os.getenv("QALT_SM86_KV", "auto").strip().lower()
    if value not in ("auto", "int8", "static"):
        raise ValueError("QALT_SM86_KV must be auto, int8 or static")
    return value


def capacity(ctx, need, current, free, small, row_bytes):
    """Keep a hot bucket. Reduce spare blocks first when memory is tight."""
    if not 0 < need <= ctx:
        raise ValueError("Invalid KV request")
    tight = free < RESERVE + UNIT * row_bytes
    unit = 2048 if tight else UNIT
    rounded = min(ctx, ((need + unit - 1) // unit) * unit)
    if current >= need and (
        current - rounded < (unit if tight else 2 * UNIT) or (not tight and small < 3)
    ):
        return current
    return rounded


def bind(stage, n, keep=0):
    """Prepare all replacement buffers before retiring graph-owned addresses."""
    import torch

    packed = stage.kv_mode == "int8"
    layers = [layer for layer in stage.layers if not layer.window]
    dev = stage.dev
    dtype = torch.int8 if packed else torch.half
    pool = torch.empty(
        (len(layers) * 2, n, 2, ROW if packed else 128), device=dev, dtype=dtype
    )
    scratch = (
        torch.empty((2, n, 2, 128), device=dev, dtype=torch.half) if packed else None
    )
    if keep:
        pool[:, :keep].copy_(stage.global_pool[:, :keep])
    views = list(pool.unbind())
    targets = [l for l in stage.layers if l.window or not packed]
    buffers = []
    it = iter(views)
    for l in targets:
        buffers.extend((l.k, l.v) if l.window else (next(it), next(it)))
    ptrs = torch.tensor([x.data_ptr() for x in buffers], device=dev, dtype=torch.long)
    caps = torch.tensor([len(x) for x in buffers], device=dev, dtype=torch.int32)
    if pool.is_cuda:
        torch.cuda.synchronize(dev)
    stage.graphs.clear()
    for i, layer in enumerate(layers):
        layer.k, layer.v = views[2 * i : 2 * i + 2]
        layer.cap = n
        layer.kv_scratch = scratch
        if packed:
            layer.kv_transfer = stage.kv_transfer
    stage.kv_ptrs, stage.kv_caps = ptrs, caps
    stage.global_pool = pool
    stage.global_cap = n
    stage.small_turns = 0


def install(stage):
    if getattr(stage, "kv_mode", None) not in ("auto", "int8"):
        return
    if stage.kv_mode == "int8":
        from .sm86_quant import transfer

        stage.kv_transfer = transfer
    bind(stage, min(stage.ctx, UNIT))


def reserve(stage, need, keep):
    import torch

    n = stage.global_cap
    if not 0 <= keep <= n:
        raise ValueError("Invalid live prefix length")
    # A shorter request can still archive the outgoing prefix for a later
    # turn. Never truncate it before the caller has retired its token list.
    need = min(max(need, keep), stage.ctx)
    stage.small_turns = stage.small_turns + 1 if need < n // 2 else 0
    if need <= n <= UNIT:
        return
    free = torch.cuda.mem_get_info(stage.dev)[0]
    stride = stage.global_pool.nbytes // n + (1024 if stage.kv_mode == "int8" else 0)
    if need > n and free < (need + UNIT) * stride + RESERVE:
        # Drop unused blocks from earlier buckets before seeking a single
        # larger allocation. Old pointers stay live until bind succeeds.
        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(stage.dev)[0]
    target = capacity(stage.ctx, need, n, free, stage.small_turns, stride)
    if target == n:
        return
    try:
        bind(stage, target, keep)
    except torch.cuda.OutOfMemoryError:
        if need > n:
            raise
        return
    if target < n:
        torch.cuda.empty_cache()


class Window:
    def __init__(self, end, rows):
        self.end, self.rows = end, rows

    def matches(self, previous, prompt):
        return (
            self.end + 2048 < len(prompt)
            and self.end <= len(previous)
            and tuple(prompt[: self.end]) == previous[: self.end]
        )

    def restore(self, stage):
        for dst, src in zip(_rings(stage, self.end), self.rows, strict=True):
            dst.copy_(src)


def _rings(stage, end):
    for layer in stage.layers:
        if not layer.window:
            continue
        offset = (end - 2047) % layer.cap
        count = min(2047, layer.cap - offset)
        for buf in (layer.k, layer.v):
            yield buf[offset : offset + count]
            if count < 2047:
                yield buf[: 2047 - count]


def checkpoint(stage, end):
    import torch

    if torch.cuda.mem_get_info(stage.dev)[0] < RESERVE + (96 << 20):
        return None
    try:
        return Window(end, [part.clone() for part in _rings(stage, end)])
    except torch.cuda.OutOfMemoryError:
        return None
