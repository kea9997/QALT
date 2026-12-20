"""Controlled isolated benchmark & exact-parity runner for QALT Native Nano."""

import argparse
import hashlib
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def make_code_prompt(tok, target_len: int):
    # Keep this checkout fixed when comparing two libraries.
    files = [
        "nano.cu",
        "long_prefill.cuh",
        "iq.cuh",
        "sm86.cuh",
        "flash.cuh",
        "pairatt.cuh",
        "overlap.cuh",
        "engine.py",
    ]
    text = "\n".join(f"// {f}\n{(HERE / f).read_text(encoding='utf-8')}" for f in files)
    intro = tok.prompt(
        "Read the following sections of a CUDA inference project. A question follows.\n"
    )[:-1]
    body = tok.encode(text + "\n")
    tail = tok.encode(
        "\nEnd of excerpts.\nIn the CUDA kernel select_long, what is the exact value of the constant K? Answer with only the integer."
    ) + [4]
    count = target_len - len(intro) - len(tail)
    ix = text.index("void select_long(")
    pos = len(tok.encode(text[:ix]))
    off = pos - count // 3
    ids = intro + [body[(i + off) % len(body)] for i in range(count)] + tail
    assert len(ids) == target_len, (len(ids), target_len)
    return ids


def make_needle_prompt(tok, target_len: int, code: str = "L42-703"):
    left_n = max(1, target_len // 3)
    left = "Archive.\n" + " blue" * left_n + f"\nTicket Z1299 = {code}\n"
    tail = "\nWhat is the value for ticket Z1299? Reply with the exact code only."
    base = tok.prompt(left + tail)
    if len(base) > target_len:
        # shrink left
        left = f"Archive.\nTicket Z1299 = {code}\n"
        base = tok.prompt(left + tail)
    pad = max(0, target_len - len(base))
    ids = tok.prompt(left + " red" * pad + tail)
    if len(ids) > target_len:
        ids = ids[: target_len - 1] + [4]
    elif len(ids) < target_len:
        ids = ids[:-1] + [243] * (target_len - len(ids)) + [4]
    assert len(ids) == target_len, (len(ids), target_len)
    return ids


def make_short_prompts(tok):
    prompts = {}
    q_ko = "대한민국의 수도와 주요 산업을 간결하게 세 문장으로 설명해 줘."
    ids48 = tok.prompt(q_ko)
    if len(ids48) < 48:
        ids48 = ids48[:-1] + tok.encode(
            " 그리고 역사적 배경과 지리적 위치도 함께 간단히 덧붙여 설명해 주세요. 자세히 정리해 주세요."
        )
    ids48 = ids48[:47] + [4]
    prompts["short_48"] = (ids48, 256, True)

    code_snip = (HERE / "nano.cu").read_text(encoding="utf-8")[:12000]
    for n, gen in [
        (79, 128),
        (256, 256),
        (512, 256),
        (2047, 128),
        (2048, 128),
        (4096, 128),
        (8192, 128),
    ]:
        p = tok.prompt("Summarize the CUDA code below in technical detail:\n" + code_snip)
        while len(p) < n:
            p = p[:-1] + tok.encode("\n" + code_snip)
        ids = p[: n - 1] + [4]
        prompts[f"ctx_{n}"] = (ids, gen, True)
    return prompts


def run_suite(lib_path: Path, out_json: Path, include_128k: bool = True):
    if __package__:
        from .engine import Engine
    else:
        from engine import Engine
    if not __debug__:
        raise RuntimeError("Run without -O to enable parity checks")
    t0 = time.perf_counter()
    e = Engine(mtp=True, fast=True, lib_path=lib_path)
    load_s = time.perf_counter() - t0
    sha = hashlib.sha256(lib_path.read_bytes()).hexdigest()
    print(f"=== Loaded {lib_path.name} ({sha[:12]}) in {load_s:.2f}s ===", flush=True)

    # Warmup
    warm_ids = e.tok.prompt("Hello world. Count from 1 to 5.")
    e.generate(warm_ids, 16, True, force=True)
    e.generate(warm_ids, 8, False, force=True)

    results = {"lib": lib_path.name, "sha256": sha, "load_s": load_s, "cases": {}, "checks": {}}

    # 1. Short & medium contexts (48 .. 8192)
    prompts = make_short_prompts(e.tok)
    for name, (ids, gen, force) in prompts.items():
        y, s = e.generate(ids, gen, True, force=force)
        acc_rate = s["accepted"] / max(1, s["drafts"])
        print(
            f"  {name:12s} | in={len(ids):6d} gen={len(y):3d} | pp={s['pp']:7.1f} | tg={s['tg']:6.2f} | acc={s['accepted']}/{s['drafts']} ({acc_rate * 100:.1f}%)",
            flush=True,
        )
        results["cases"][name] = dict(
            ids=y, prompt_sha=hashlib.sha256(str(ids).encode()).hexdigest(), **s
        )

    # 2. Long contexts: 16K, 32K, 64K, 130944 (needle + code)
    long_specs = [
        ("needle_16k", make_needle_prompt(e.tok, 16384), 96, True, None),
        ("code_16k", make_code_prompt(e.tok, 16384), 96, False, 48),
        ("needle_32k", make_needle_prompt(e.tok, 32768), 96, True, None),
        ("needle_64k", make_needle_prompt(e.tok, 65536), 96, True, None),
    ]
    if include_128k:
        long_specs.append(("needle_128k", make_needle_prompt(e.tok, 130944), 96, True, None))
        long_specs.append(("code_128k", make_code_prompt(e.tok, 130944), 96, False, 48))

    for name, ids, gen, force, budget in long_specs:
        y, s = e.generate(ids, gen, True, force=force, budget=budget)
        txt = e.tok.decode(y).split("[/THINK]")[-1].split("</s>")[0].strip()
        ok = ("L42-703" in txt) if "needle" in name else ("2048" in txt)
        acc_rate = s["accepted"] / max(1, s["drafts"])
        print(
            f"  {name:12s} | in={len(ids):6d} gen={len(y):3d} | pp={s['pp']:7.1f} | tg={s['tg']:6.2f} | acc={s['accepted']}/{s['drafts']} ({acc_rate * 100:.1f}%) | ok={ok}",
            flush=True,
        )
        results["cases"][name] = dict(
            ids=y,
            answer=txt[:120],
            ok=ok,
            prompt_sha=hashlib.sha256(str(ids).encode()).hexdigest(),
            **s,
        )

    # 3. Prefix cache parity tests (MTP on & off, aligned hit, +3 tail, +32 continuation)
    base_512 = prompts["ctx_512"][0]
    for spec in (True, False):
        for n in (144, 256, 512):
            ids = base_512[:n]
            y_ref, _ = e.generate(ids, 32, spec, force=True)
            y_m, d_m = e.generate(ids, 32, spec, force=True, prefix_cache=True)
            assert d_m["cached_tokens"] == 0 and y_m == y_ref, (spec, n, "miss", d_m)
            y_h, d_h = e.generate(ids, 32, spec, force=True, prefix_cache=True)
            assert d_h["cached_tokens"] == n and y_h == y_ref, (spec, n, "hit", d_h)
            for tail_len in (3, 32):
                ext = ids + [243] * tail_len
                y_ec, d_ec = e.generate(ext, 32, spec, force=True, prefix_cache=True)
                y_eu, _ = e.generate(ext, 32, spec, force=True)
                assert d_ec["cached_tokens"] == n and y_ec == y_eu, (spec, n, tail_len, d_ec)
                e.generate(ids, 4, spec, force=True, prefix_cache=True)
    results["checks"]["prefix_cache"] = "PASS"
    print("  prefix_cache checks: PASS", flush=True)

    # 4. MTP vs non-MTP exact parity on 512, 2047 and 4096 tokens
    for name in ("ctx_512", "ctx_2047", "ctx_4096"):
        ids = prompts[name][0]
        y_nomtp, _ = e.generate(ids, 32, False, force=True)
        y_mtp = results["cases"][name]["ids"][:32]
        assert y_nomtp == y_mtp, (name, "MTP!=NoMTP", y_nomtp[:10], y_mtp[:10])
    results["checks"]["mtp_vs_nomtp"] = "PASS"
    print("  mtp_vs_nomtp checks: PASS", flush=True)

    # 5. VRAM lending smoke check (4096 MiB loan + restore)
    free, lent = e.lend(4096)
    try:
        assert free >= 4096 and lent > 0
        y_loan, _ = e.generate(prompts["short_48"][0], 16, True, force=True)
        assert y_loan == results["cases"]["short_48"]["ids"][:16], "loan output mismatch"
    finally:
        _, lent = e.lend(0)
    assert lent == 0
    y_post, _ = e.generate(prompts["short_48"][0], 16, True, force=True)
    assert y_post == results["cases"]["short_48"]["ids"][:16], "post-loan output mismatch"
    results["checks"]["vram_loan"] = "PASS"
    print("  vram_loan checks: PASS", flush=True)

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2))
    print(f"Saved: {out_json}", flush=True)


def compare(base_path: Path, cand_path: Path):
    b = json.loads(base_path.read_text())
    c = json.loads(cand_path.read_text())
    if not b["cases"] or b["cases"].keys() != c["cases"].keys():
        raise SystemExit("Benchmark cases differ or are empty")
    for name, case in b["cases"].items():
        if case["prompt_sha"] != c["cases"][name]["prompt_sha"]:
            raise SystemExit(
                f"Prompt mismatch for {name}. Run both libraries from the same checkout."
            )
    print("\n=== A/B COMPARISON ===")
    print(
        f"{'Case':12s} | {'PP Base':>8s} -> {'PP New':>8s} ({'Δ%':>6s}) | {'TG Base':>7s} -> {'TG New':>7s} ({'Δ%':>6s}) | Parity"
    )
    print("-" * 88)
    all_exact = True
    for name, br in b["cases"].items():
        cr = c["cases"][name]
        pp_d = (cr["pp"] / br["pp"] - 1.0) * 100.0
        tg_d = (cr["tg"] / br["tg"] - 1.0) * 100.0
        n_match = sum(1 for x, y in zip(br["ids"], cr["ids"]) if x == y)
        exact = br["ids"] == cr["ids"]
        if not exact:
            all_exact = False
        parity = f"EXACT ({len(cr['ids'])})" if exact else f"DIFF ({n_match}/{len(cr['ids'])})"
        print(
            f"{name:12s} | {br['pp']:8.1f} -> {cr['pp']:8.1f} ({pp_d:+5.1f}%) | {br['tg']:7.2f} -> {cr['tg']:7.2f} ({tg_d:+5.1f}%) | {parity}"
        )
    print(f"\nALL TOKENS EXACT MATCH: {all_exact}")
    return all_exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    run = cmds.add_parser("run", help="run the GPU benchmark and parity checks")
    run.add_argument("lib", type=Path, metavar="lib.so")
    run.add_argument("out", type=Path, metavar="out.json")
    run.add_argument("--no-128k", action="store_true", help="skip the two 130,944-token cases")
    diff = cmds.add_parser("compare", help="compare throughput and token IDs on CPU")
    diff.add_argument("base", type=Path, metavar="base.json")
    diff.add_argument("cand", type=Path, metavar="cand.json")
    args = parser.parse_args()
    if args.cmd == "run":
        run_suite(args.lib, args.out, include_128k=not args.no_128k)
    elif not compare(args.base, args.cand):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
