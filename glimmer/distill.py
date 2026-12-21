"""Local, offline experiments on the Glimmer DFlash-2 candidate selector.
No checkpoint is installed and no target parameter is optimized.
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .engine import Shards
from .tree import fitted


def capture(args):
    from transformers import AutoTokenizer

    from .__main__ import encode
    from .engine import Glimmer

    cases = args.prompts.read_text(encoding="utf8").splitlines()
    if not cases or not all(s.strip() for s in cases) or len(set(cases)) != len(cases):
        raise ValueError("Expected one distinct nonempty prompt per line")
    t = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    inputs = [encode(t, s, "low") for s in cases]
    if max(map(len, inputs)) + 288 > 8192:
        raise ValueError("Prompt exceeds capture context")
    args.directory.mkdir(parents=True, exist_ok=False)
    e = Glimmer(
        args.model,
        ctx=8192,
        devices=(args.device,),
        assistant=args.assistant,
        prefill_cache=False,
    )
    d = e.draft
    head = d.head

    def record(h):
        d.hs = h.clone()
        return head(h)

    d.head = record
    old = d.propose

    def propose(*params):
        table = old(*params)
        records.append((params[2] - len(ids), params[3], d.hs.cpu(), table.clone()))
        return table

    d.propose = propose
    with torch.inference_mode():
        for i, ids in enumerate(inputs):
            f = args.directory / f"{i:02d}.pt"
            records = []
            out, _ = e.generate(ids, 288)
            if not records or not all(
                out[o] == a
                and h.shape == (15, 6656)
                and torch.isfinite(t).all()
                and torch.isfinite(h).all()
                for o, a, h, t in records
            ):
                raise ValueError("Invalid or empty teacher trace")
            torch.save((ids, out, records), f.with_suffix(".tmp"))
            f.with_suffix(".tmp").rename(f)
            print(i, len(out), len(records))


def read(f):
    return torch.load(f, map_location="cpu", weights_only=True)


def extract(f, rank):
    ids, out, seq = read(f)
    if not seq or not ids or not out:
        raise ValueError("Empty training trace")
    offsets, anchors, h, table = zip(*seq)
    if offsets[0] != 0 or any(
        not 0 <= o < len(out) - 1 or out[o] != a for o, a in zip(offsets, anchors)
    ):
        raise ValueError("Anchor is inconsistent with the teacher sequence")
    h = torch.stack(h)
    q = (h.flatten(0, 1).float() @ rank.T).half().float().reshape(len(seq), 15, 256)
    table = torch.stack(table)
    if not (torch.isfinite(q).all() and torch.isfinite(table).all()):
        raise ValueError("Non-finite training features")
    ids16 = table[:, :, :16]
    if (ids16 != ids16.long()).any() or (ids16 < 0).any() or (ids16 >= 202048).any():
        raise ValueError("Invalid candidate IDs")
    return (
        torch.tensor(ids + out, dtype=torch.int32),
        len(ids),
        torch.tensor(offsets),
        q,
        table,
    )


def trainset(items):
    ds = []
    for hist, p, offset, h, t in items:
        ids = t[:, :, :16].long()
        y = p + offset[:, None] + torch.arange(15)
        gold = hist[(y + 1).clamp_max(len(hist) - 1)]
        match = gold[:, :, None] == ids
        prev = hist[y.clamp_max(len(hist) - 1)]
        prev_ids = torch.cat((prev[:, :1, None].expand(-1, -1, 16), ids[:, :-1]), dim=1)
        pm = prev_ids == prev[:, :, None]
        mask = match.any(-1) & pm.any(-1) & (y + 1 < len(hist))
        r, c = mask.nonzero(as_tuple=True)
        base = t[r, c, 16:].reshape(-1, 16, 16)[
            torch.arange(len(r)), pm[mask].long().argmax(-1)
        ]
        # Conditional scores for the true predecessor. No lookahead input at inference.
        ds.append(
            (h[mask], prev[mask], ids[mask], base, match[mask].long().argmax(-1), c)
        )
    if not any(len(row[0]) for row in ds):
        raise ValueError("No covered teacher transitions")
    return tuple(torch.cat(xs) for xs in zip(*ds))


def fit(args):
    torch.set_num_threads(6)
    torch.manual_seed(7741)
    f = Shards(args.assistant)
    rank, pred, succ = [
        f.read("candidate_selector." + key, "cpu").half().float()
        for key in (
            "hidden_projection.weight",
            "predecessor_codebook",
            "successor_codebook",
        )
    ]
    files = sorted(args.directory.glob("[0-9]*.pt"), key=lambda p: int(p.stem))
    if not 0 < args.split < len(files):
        raise ValueError("Need separate train and validation traces")
    args.output.mkdir(exist_ok=False, parents=True)
    data = [extract(path, rank) for path in files]
    keys = [tuple(x[0][: x[1]].tolist()) for x in data]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate tokenized inputs")
    train = trainset(data[: args.split])
    valid = trainset(data[args.split :])

    def logits(ds, m, idx):
        h, prev, ids, base, target, c = (x[idx] for x in ds)
        change = (h @ m.T) * pred[prev]
        return base + torch.bmm(succ[ids], change.unsqueeze(2)).squeeze(-1), target, c

    @torch.no_grad()
    def assess(ds, m):
        x, y, _ = logits(ds, m, slice(None))
        return round(F.cross_entropy(x, y).item(), 6), round(
            (x.argmax(-1) == y).float().mean().item(), 6
        )

    @torch.no_grad()
    def replay(m, items):
        total = 0
        per = []
        for hist, p, offset, h, t in items:
            ids = t[:, :, :16].long()
            prev = torch.cat(
                (hist[p + offset][:, None, None].expand(-1, 1, 16), ids[:, :-1]), dim=1
            )
            change = h @ m.T
            u = t.clone()
            u[:, :, 16:] += (
                (pred[prev] * change[:, :, None, :]) @ succ[ids].transpose(-1, -2)
            ).flatten(2)
            acc = 0
            for j, o in enumerate(offset.tolist()):
                _, _, edges = fitted(u[j], hist, p + o + 1)
                cur = 0
                for v in hist[p + o + 1 : p + o + 16].tolist():
                    cur = edges.get((cur, v))
                    if cur is None:
                        break
                    acc += 1
            total += acc
            per.append(acc)
        return total, per

    zero = torch.zeros(256, 256)
    print("rows", len(train[0]), len(valid[0]))
    print(
        "baseline",
        assess(train, zero),
        assess(valid, zero),
        replay(zero, data[args.split :]),
    )
    for dim, lr in [(8, 0.002), (32, 0.001), (1, 0.001)]:
        a = torch.nn.Parameter(torch.randn(dim, 256) / 16)
        b = torch.nn.Parameter(torch.zeros(256, dim))
        if dim == 1:
            a = torch.nn.Parameter(torch.zeros(256))
        opt = torch.optim.AdamW([a, b], lr=lr, weight_decay=0.03)

        def matrix(a=a, b=b, dim=dim):
            return torch.diag(a) if dim == 1 else b @ a

        for epoch in range(1, 7):
            for idx in torch.randperm(len(train[0])).split(512):
                m = matrix()
                z, y, c = logits(train, m, idx)
                w = 1 / (1 + c * 0.2)
                loss = (F.cross_entropy(z, y, reduction="none") * w).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([a, b], 0.5)
                opt.step()
            m = matrix().detach()
            res = replay(m, data[args.split :])
            print(
                dim,
                epoch,
                round(m.norm().item(), 4),
                assess(train, m),
                assess(valid, m),
                res,
            )
            if not torch.isfinite(m).all():
                raise ValueError("Divergent update")
            save_file(
                {"delta": m.contiguous()},
                args.output / f"delta-{dim}-{epoch}.safetensors",
            )


def folded_projection(base, path):
    """Fold a learned delta into a fresh copy of the original selector for A/B runs."""
    delta = load_file(path, device="cpu")["delta"]
    if (
        base.shape != (256, 6656)
        or delta.shape != (256, 256)
        or delta.dtype != torch.float32
    ):
        raise ValueError("Incompatible projection or update")
    rank = base.detach().cpu().half().float()
    out = (rank + delta @ rank).half()
    if not torch.isfinite(out).all():
        raise ValueError("Invalid folded projection")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    tasks = p.add_subparsers(required=True)
    c = tasks.add_parser("capture")
    c.set_defaults(action=capture)
    c.add_argument("model", type=Path)
    c.add_argument("prompts", type=Path)
    c.add_argument("--device", type=int, default=1)
    f = tasks.add_parser("fit")
    f.set_defaults(action=fit)
    f.add_argument("output", type=Path)
    f.add_argument("--split", type=int, required=True)
    for task in (c, f):
        task.add_argument("assistant", type=Path)
        task.add_argument("directory", type=Path)
    args = p.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
