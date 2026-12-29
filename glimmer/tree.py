"""16-node verification. Only a target-selected path is committed."""

import ctypes as C
import heapq
import math

import torch

from .ops import I, P, invoke, lib

lib.tree_join.argtypes = [P] * 7 + [I, I, I, P]
lib.tree_move.argtypes = [P, P, P, I, I, I, P]
lib.treekv.argtypes = [P] * 7 + [I, I, P]


def branch(ids, scores, anchor, temp=0.85):
    # Maximize the expected number of verified tokens under a conditional
    # distribution from the DFlash selector. No target logit is modified.
    frontier = []
    tokens = [anchor]
    depths = [0]
    masks = [1]
    edges = {}

    def expand(node, prev, reach):
        depth = depths[node]
        row = scores[depth][prev]
        top = max(row)
        weights = [math.exp((s - top) / temp) for s in row]
        scale = reach / sum(weights)
        for idx, w in enumerate(weights):
            heapq.heappush(frontier, (-w * scale, node, idx))

    expand(0, 0, 1.0)
    for j in range(1, 16):
        neg, parent, k = heapq.heappop(frontier)
        depth = depths[parent] + 1
        token = ids[depth - 1][k]
        tokens.append(token)
        depths.append(depth)
        masks.append(masks[parent] | (1 << j))
        edges[(parent, token)] = j
        if j < 15:
            expand(j, k, -neg)
    return tokens, depths + masks, edges


def walk(verified, edges):
    node = 0
    path = []
    while node is not None:
        path.append(node)
        node = edges.get((node, verified[node]))
    return path


def attend(q, k, v, cq, prefix, pos, info, window):
    # Flash covers [pos+row-2047,pos) for local heads. Tree keys are
    # separate and merged using the prefix log-sum-exp.
    result = torch.ops.aten._flash_attention_forward(
        q,
        k,
        v,
        cq,
        prefix,
        16,
        len(k),
        0.0,
        False,
        False,
        window_size_left=2031 if window else -1,
        window_size_right=-1,
    )
    a, lse = result[:2]
    if not (
        lse.dtype == torch.float32
        and lse.numel() >= 512
        and lse.stride(-1) == 1
        and lse.size(-2) == 32
        and lse.size(-1) >= 16
        and a.is_contiguous()
    ):
        raise RuntimeError(
            f"Unexpected flash metadata {lse.shape} {lse.stride()} {a.stride()}"
        )
    invoke(
        lib.tree_join,
        q,
        k,
        v,
        a,
        lse,
        pos,
        info,
        int(bool(window)),
        lse.stride(-2),
        len(k),
    )
    return a


def commit(stages, taps, path, start):
    if path == list(range(len(path))):
        return taps
    indexes = {}
    for stage in stages:
        with torch.cuda.device(stage.dev):
            index = torch.tensor(path, device=stage.dev, dtype=torch.int32)
            indexes[index.device] = index
            if getattr(stage, "kv_mode", None) == "int8":
                # Gather before overwriting the selected tree. Include all scales.
                slab = stage.global_pool[:, start : start + 16]
                slab[:, : len(path)].copy_(slab.index_select(1, index))
            invoke(
                lib.tree_move,
                stage.kv_ptrs,
                stage.kv_caps,
                index,
                len(path),
                start,
                len(stage.kv_ptrs),
            )
    # Pad with a valid row so the proposer can reuse the fixed graph.
    return [
        x.index_select(
            0, torch.nn.functional.pad(indexes[x.device], (0, 16 - len(path)))
        )
        for x in taps
    ]


def chain(ids, scores):
    prev = 0
    out = []
    for row, edges in zip(ids, scores):
        s = edges[prev]
        prev = max(range(16), key=s.__getitem__)
        out.append(row[prev])
    return out


lib.branch_attn.argtypes = [P] * 7 + [I, I, I, P]
lib.select16.argtypes = [P, P, I, P, C.c_float, C.c_float]


def packed(q, k, v, pos, info, window, capacity, cap):
    upper = min(capacity, 2047) if window else capacity
    splits = (upper + 16 + 63) // 64
    tmp = q.new_empty(512 * splits * 132, dtype=torch.float32)
    out = torch.empty_like(q)
    invoke(
        lib.branch_attn, q, k, v, out, tmp, pos, info, int(bool(window)), splits, cap
    )
    return out


def fitted(table, history, length, temp=1.0, entropy=0.3):
    if (
        table.shape != (15, 272)
        or table.dtype != torch.float32
        or not table.is_contiguous()
        or table.device.type != "cpu"
        or history.device.type != "cpu"
        or history.dtype != torch.int32
        or not history.is_contiguous()
        or not 1 <= length <= history.numel()
    ):
        raise ValueError("Invalid draft lattice or history")
    out = torch.empty(64, dtype=torch.int32, device="cpu")
    if lib.select16(
        table.data_ptr(), history.data_ptr(), length, out.data_ptr(), temp, entropy
    ):
        raise RuntimeError("selector failed")
    values = out.tolist()
    edges = {(values[i + 48], values[i]): i for i in range(1, 16)}
    return values[:16], values[16:48], edges


def unpack(table):
    return table[:, :16].int().tolist(), table[:, 16:].view(15, 16, 16).tolist()
