"""Run on SM120. No model files needed."""

import unittest
from functools import partial

import numpy as np

from glimmer.sm120 import GPU, P


def bf(x):
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((bits + 32767 + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def fp(x):
    return (x.astype(np.uint32) << 16).view(np.float32)


def decode(w, s):
    code = np.stack([w & 15, w >> 4], -1).reshape(len(w), -1)
    values = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], np.float32)
    e = (s >> 3).astype(int)
    scale = np.where(e == 0, s / 512, (1 + (s & 7) / 8) * 2.0 ** (e - 7))
    return (values[code & 7] * np.where(code & 8, -1, 1) * scale.repeat(16, 1)).astype(
        np.float32
    )


class LookupTests(unittest.TestCase):
    def test_longest_recent_match(self):
        from glimmer.nvfp4_draft import PromptLookup

        lookup = PromptLookup([9, 1, 2, 3, 7, 1, 2, 3, 8, 1, 2, 3])
        self.assertEqual(lookup.continuation("".join(map(chr, [9, 1, 2, 3]))), 7)
        self.assertEqual(lookup.continuation("".join(map(chr, [1, 2, 3]))), 8)
        self.assertIsNone(lookup.continuation("".join(map(chr, [2, 3]))))
        self.assertIsNone(
            PromptLookup([1, 2, 3]).continuation("".join(map(chr, [1, 2, 3])))
        )

    def test_token_lookup_reference(self):
        from glimmer.nvfp4_draft import PromptLookup

        rng = np.random.default_rng(809)
        ids = rng.choice([0, 1, 2, 0xD800, 202047], size=1024).tolist()
        lookup = PromptLookup(ids)
        for j in range(0, 1024, 7):
            suffix = ids[max(0, j - 22) : j]
            expected = None
            for size in range(min(len(suffix), 16), 2, -1):
                choices = [
                    ids[i]
                    for i in range(size, len(ids))
                    if ids[i - size : i] == suffix[-size:]
                ]
                if choices:
                    expected = choices[-1]
                    break
            self.assertEqual(lookup.continuation("".join(map(chr, suffix))), expected)

    def test_conditional_prior(self):
        from glimmer.nvfp4_draft import branches

        row = [0.0, 0.1] + [-20.0] * 14
        lattice = [list(range(16)) + row * 16 for _ in range(15)]
        base, _, _ = branches(lattice, 19)
        tuned, _, edges = branches(lattice, 19, calibrated=True)
        self.assertEqual(base[1], 1)
        self.assertEqual(tuned[1], 0)
        other = edges[0, 1]
        self.assertLess(edges[other, 1], edges[other, 0])
        row = [0.1, 0.0] + [-20.0] * 14
        lattice = [list(range(16)) + row * 16 for _ in range(15)]
        tuned, _, edges = branches(lattice, 19, 1.6, calibrated=True, residual=True)
        self.assertEqual(tuned[1], 0)
        alternate = edges[0, 1]
        self.assertLess(edges[alternate, 1], edges[alternate, 0])

    def test_recent_tokens_keep_their_weight(self):
        from glimmer.nvfp4_draft import branches

        row = [0.2, 0.0] + [-20.0] * 14
        lattice = [list(range(16)) + row * 16 for _ in range(15)]
        seen = {0, 1}
        recent, _, _ = branches(lattice, 1, seen=seen)
        earlier, _, _ = branches(lattice, 1, history=[0], seen=seen)
        self.assertEqual(recent[1], 1)
        self.assertEqual(earlier[1], 0)
        self.assertEqual(seen, {0, 1})

    def test_head_switch_has_separate_graphs(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from glimmer.nvfp4_draft import Draft, PromptLookup

        captured = {}

        def replay(key, build):
            if key not in captured:
                build()
                captured[key] = True

        gpu = Mock()
        gpu.replay.side_effect = replay
        draft = Draft.__new__(Draft)
        draft.e = SimpleNamespace(
            g=gpu, tree=True, graphs=True, grouped=True, residual_draft=True, start=None
        )
        draft.head = object()
        draft.temperature = 1.4
        draft.ids = [0, 0]
        draft.edges = None
        draft.scores = np.zeros((15, 272), np.float32)
        draft.forward = Mock()
        with patch("glimmer.nvfp4_draft.branches"):
            draft.propose(200, 3)
            draft.propose(4096, 3, PromptLookup([1, 2, 3, 4]))
            draft.propose(250, 3)
        self.assertEqual(
            [call.args for call in draft.forward.call_args_list], [(True,), (False,)]
        )
        self.assertEqual(len(captured), 2)

    def test_copy_mass(self):
        from glimmer.nvfp4_draft import PromptLookup, branches

        # The leader has about 60% of the assistant mass. A matching
        # continuation should outrank it even from outside the shortlist.
        row = [0.4, 0.0] + [-20.0] * 14
        lattice = [list(range(16)) + row * 16 for _ in range(15)]
        for token in (15, 12000):
            lookup = PromptLookup([9, 8, 7, token])
            tokens, _, edges = branches(lattice, 7, 1.0, lookup, [9, 8])
            self.assertEqual(tokens[1], token)
            self.assertEqual(edges[0, token], 1)
            self.assertEqual(len(edges), 15)

    def test_copy_proposals(self):
        from glimmer.nvfp4 import STOP
        from glimmer.nvfp4_draft import PromptLookup, branches

        # An ID missing from the draft shortlist can be verified as a
        # sibling. STOP itself never needs a speculative descendant.
        options = [*STOP, *range(30, 44)]
        lattice = [options + ([1.0, 0.5] + [0.0] * 14) * 16 for _ in range(15)]
        prompt = PromptLookup([9, 8, 7, 202047, 0, 1])
        plain, _, plain_edges = branches(lattice, 7, 1.4)
        self.assertTrue(set(STOP).isdisjoint(plain))
        self.assertEqual(len(plain_edges), 15)
        tokens, layout, edges = branches(lattice, 7, 1.4, prompt, [9, 8])
        self.assertEqual(tokens[edges[0, 202047]], 202047)
        self.assertTrue(set(STOP).isdisjoint(tokens))
        self.assertEqual(len(edges), 15)
        self.assertEqual(len(tokens), 16)
        for (parent, token), child in edges.items():
            path = layout[16 + 16 * child : 17 + 16 * child + layout[child]]
            self.assertEqual(path[0], 0)
            self.assertTrue(np.all(np.diff(path) > 0))
            self.assertEqual(path[-2:].tolist(), [parent, child])
            self.assertEqual(tokens[child], token)
        # A shortlist entry which is also proposed by lookup must not fork twice.
        tokens, _, edges = branches(
            lattice, 7, 1.4, PromptLookup([9, 8, 7, 32]), [9, 8]
        )
        self.assertIn((0, 32), edges)
        self.assertEqual(len(edges), 15)
        self.assertNotIn(202047, tokens)


class Blackwell(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = GPU()

    @classmethod
    def tearDownClass(cls):
        cls.g.close()

    def test_pinned_graph_replay(self):
        g = self.g
        source = g.pinned(289, np.int32)
        result = g.pinned(16, np.int32)
        buf = g.alloc(source.nbytes)

        def copy():
            g.upload(source, buf)
            g.download(buf, result)

        for i in range(3):
            source[:] = np.arange(289) + i * 1000
            g.replay("pinned-transfer", copy)
            g.sync()
            np.testing.assert_array_equal(source[:16], result)

    def test_mma(self):
        g = self.g
        rng = np.random.default_rng(130)
        for m, n, k in ((1, 64, 256), (13, 128, 512), (16, 128, 6656), (64, 128, 6656)):
            w, x = [rng.integers(0, 256, (size, k // 2), np.uint8) for size in (n, m)]
            ws, xs = [
                rng.integers(32, 80, (size, k // 16), np.uint8) for size in (n, m)
            ]
            alpha = np.linspace(0.001, 0.002, n, dtype=np.float32)
            out = g.alloc(m * n * 2)
            args = [g.put(t) for t in (w, ws, x, xs, alpha)]
            g.replay(
                ("mma", m),
                partial(
                    g.launch,
                    "mma4",
                    (n // 64, (m + 7) // 8, 1),
                    128,
                    *args,
                    out,
                    m,
                    n,
                    k,
                ),
            )
            actual = fp(g.get(out, (m, n), np.uint16))
            ref = decode(x, xs) @ decode(w, ws).T * alpha
            np.testing.assert_allclose(actual, ref, rtol=0.005, atol=0.0005)
            packed, scales = g.alloc(w.nbytes), g.alloc(ws.nbytes)
            g.launch("reorder4", n * k // 4096, 128, *args[:2], packed, scales, k)
            g.launch(
                "packed4",
                (n // 64, (m + 15) // 16, 1),
                128,
                packed,
                scales,
                *args[2:],
                out,
                m,
                n,
                k,
            )
            np.testing.assert_array_equal(fp(g.get(out, (m, n), np.uint16)), actual)
            g.launch(
                "wide4", (n // 64, 1, 1), 128, packed, scales, *args[2:], out, m, n, k
            )
            np.testing.assert_array_equal(fp(g.get(out, (m, n), np.uint16)), actual)

    def test_fused_mlp_layout(self):
        g = self.g
        rng = np.random.default_rng(1917)
        alpha = g.put(np.array([0.002], np.float32))
        for gated, k in enumerate((6656, 19968)):
            for rows in (1, 16, 19):
                tiles = (rows + 15) // 16
                groups = tiles * k
                src = g.put(bf(rng.normal(size=(rows, k * (gated + 1)))))
                q, s = g.alloc(groups * 8), g.alloc(groups)
                old = g.alloc(groups * 8), g.alloc(groups)
                new = g.alloc(groups * 8), g.alloc(groups)
                x = src
                if gated:
                    x = g.alloc(rows * k * 2)
                    g.launch("swiglu", rows * k // 256, 256, src, x)
                g.launch(
                    "encode4",
                    (rows * (k // 16) + 127) // 128,
                    128,
                    x,
                    q,
                    s,
                    alpha,
                    rows,
                    k // 16,
                    rows,
                    0,
                )
                g.launch("interleave4", groups // 256, 128, q, s, *old, rows, k)
                g.launch(
                    "encode_tile",
                    (groups + 127) // 128,
                    128,
                    src,
                    *new,
                    alpha,
                    rows,
                    k,
                    gated,
                )
                for a, b, size in zip(old, new, (groups * 8, groups)):
                    np.testing.assert_array_equal(
                        g.get(a, (size,), np.uint8), g.get(b, (size,), np.uint8)
                    )

    def test_interleaved(self):
        g = self.g
        rng = np.random.default_rng(592)
        n, k = 128, 512
        w = rng.integers(0, 256, (n, k // 2), np.uint8)
        ws = rng.integers(32, 65, (n, k // 16), np.uint8)
        alpha = np.linspace(0.001, 0.002, n, dtype=np.float32)
        weights, scales, mult = [g.put(a) for a in (w, ws, alpha)]
        pw, ps = g.alloc(w.nbytes), g.alloc(ws.nbytes)
        q, s = g.alloc(144 * k * 2), g.alloc(144 * k // 16)
        dst = g.alloc(144 * n * 4)
        for m in [1, 16, 27, 57, 128, 129]:
            x = rng.integers(0, 256, (m, k // 2), np.uint8)
            xs = rng.integers(32, 65, (m, k // 16), np.uint8)
            g.launch("reorder4", n * k // 4096, 128, weights, scales, pw, ps, k)
            b = (m + 15) // 16
            g.launch("interleave4", b * k // 256, 128, g.put(x), g.put(xs), q, s, m, k)
            width, height = (
                (16, 16)
                if m <= 16
                else (64, 16)
                if m <= 32
                else (128, 64)
                if m <= 64
                else (128, 128)
            )
            g.launch(
                f"tile4_{width}_{height}",
                (n // width, (m + height - 1) // height, 1),
                128,
                pw,
                ps,
                q,
                s,
                mult,
                dst,
                m,
                n,
                k,
            )
            ref = decode(x, xs) @ decode(w, ws).T * alpha
            np.testing.assert_allclose(
                fp(g.get(dst, (m, n), np.uint16)), ref, rtol=0.005, atol=0.0005
            )
            g.launch("reorder16", n * k // 2048, 128, weights, scales, pw, ps, k)
            xb = bf(rng.normal(size=(m, k)))
            g.launch("interleave16", b * k // 64, 128, g.put(xb), q, m, k)
            ref = fp(xb) @ fp(bf(decode(w, ws) * alpha[:, None])).T
            for width, height in [(16, 16), (8, 16)] if m <= 32 else [(32, 64)]:
                threads = 256 if height == 16 else 128
                grid = n * 128 // (width * threads), (m + height - 1) // height, 1
                g.launch(
                    f"tile16_{width}_{height}",
                    grid,
                    threads,
                    pw,
                    ps,
                    mult,
                    q,
                    dst,
                    m,
                    n,
                    k,
                )
                np.testing.assert_allclose(
                    fp(g.get(dst, (m, n), np.uint16)), ref, rtol=0.005, atol=0.0005
                )
            if m <= 32:
                reference = g.get(dst, (m, n), np.uint16)
                g.launch(
                    "output16",
                    (n // 8, (m + 15) // 16, 1),
                    128,
                    pw,
                    ps,
                    mult,
                    q,
                    dst,
                    m,
                    n,
                    k,
                )
                np.testing.assert_array_equal(g.get(dst, (m, n), np.uint16), reference)
            if m <= 16:
                g.launch("score16", n // 32, 256, pw, ps, mult, q, dst, m, n, k)
                np.testing.assert_allclose(
                    g.get(dst, (m, n), np.float32), ref, rtol=0.0001, atol=0.00001
                )

    def test_bf16(self):
        g = self.g
        rng = np.random.default_rng(999)
        n, k = 128, 6656
        w = rng.integers(0, 256, (n, k // 2), np.uint8)
        ws = rng.integers(12, 72, (n, k // 16), np.uint8)
        scale = np.linspace(0.001, 0.002, n, dtype=np.float32)
        weights = fp(bf(decode(w, ws) * scale[:, None]))
        for m in (1, 16):
            x = bf(rng.normal(size=(m, k)))
            args = [g.put(t) for t in (w, ws, scale, x)]
            out = g.alloc(m * n * 2)
            if m == 1:
                g.launch("gemv4", n // 4, 128, *args, out, n, k // 16)
            else:
                g.launch("mma16", (n // 64, m // 8, 1), 128, *args, out, m, n, k)
            np.testing.assert_allclose(
                fp(g.get(out, (m, n), np.uint16)),
                fp(x) @ weights.T,
                rtol=0.005,
                atol=0.0001,
            )
            pw, ps = g.alloc(w.nbytes), g.alloc(ws.nbytes)
            g.launch("reorder16", n * k // 2048, 128, *args[:2], pw, ps, k)
            g.launch("packed16", (n // 32, 1, 1), 128, pw, ps, *args[2:], out, m, n, k)
            np.testing.assert_allclose(
                fp(g.get(out, (m, n), np.uint16)),
                fp(x) @ weights.T,
                rtol=0.005,
                atol=0.0001,
            )

    def test_planes_and_cublas(self):
        import ctypes

        from glimmer.lt_fp4 import Lt

        g = self.g
        rng = np.random.default_rng(512)
        m, n, k = 256, 384, 512
        w = rng.integers(0, 256, (n, k // 2), np.uint8)
        s = rng.integers(32, 72, (n, k // 16), np.uint8)
        raw, rs, p, ps, out = [g.put(t) for t in (w, s, w, s, w)]
        for b in (4, 16):
            g.launch(
                f"reorder{b}",
                n * k // (4096 if b == 4 else 2048),
                128,
                raw,
                rs,
                p,
                ps,
                k,
            )
            g.launch(f"restore{b}", n * k // 4096, 128, p, out, k)
            np.testing.assert_array_equal(g.get(out, w.shape, np.uint8), w)
        x = bf(rng.normal(size=(m, k)))
        token_scale = g.alloc(m * 4)
        xv = g.put(x)
        g.launch("row_scale", m, 256, xv, token_scale, k)
        scales = g.get(token_scale, m, np.float32)
        np.testing.assert_allclose(
            scales, np.max(np.abs(fp(x)), axis=1) / 2688, rtol=1e-6
        )
        codes = g.alloc(m * k // 2)
        packed = g.alloc(m * k // 16)
        g.launch(
            "encode_lt", m * k // 2048, 128, xv, codes, packed, token_scale, m, k, 1
        )
        xs = (
            g.get(packed, (m // 128, k // 64, 32, 4, 4), np.uint8)
            .transpose(0, 3, 2, 1, 4)
            .reshape(m, k // 16)
        )
        sw = g.put(s.reshape(n // 128, 4, 32, k // 64, 4).transpose(0, 3, 2, 1, 4))
        try:
            lt = Lt(g)
        except OSError as exc:
            self.skipTest(str(exc))
        try:
            dst = g.alloc(m * n * 2)
            lt.run(n, m, k, raw, sw, codes, packed, dst, ctypes.c_float(0.002))
            ref = (
                decode(g.get(codes, (m, k // 2), np.uint8), xs) @ decode(w, s).T * 0.002
            )
            np.testing.assert_allclose(
                fp(g.get(dst, (m, n), np.uint16)), ref, rtol=0.005, atol=0.0005
            )
        finally:
            lt.close()

    def test_odd_attention_rows(self):
        # Check both attention projections and the deferred scale of the
        # last real row, including the partial tile before padding.
        import ctypes
        from types import SimpleNamespace

        from glimmer.lt_fp4 import Lt
        from glimmer.nvfp4 import Linear

        g = self.g
        rows, k, padded = 513, 256, 640
        rng = np.random.default_rng(45)
        x = bf(rng.normal(size=(rows, k)))
        x[-1] = x[0]
        try:
            lt = Lt(g)
        except OSError as exc:
            self.skipTest(str(exc))
        try:
            for n in (6656, 8704):
                obj = Linear.__new__(Linear)
                obj.residual = False
                obj.g = SimpleNamespace(
                    lt=lt,
                    launch=g.launch,
                    repack=(g.alloc(n * k // 2),),
                    lt_inputs=(
                        g.alloc(padded * k // 2),
                        g.alloc(padded * k // 16),
                        g.alloc(padded * 4),
                    ),
                )
                obj.n, obj.k, obj.activation, obj.alpha = (
                    n,
                    k,
                    None,
                    ctypes.c_float(0.002),
                )
                obj.w = g.put(rng.integers(0, 256, n * k // 2, np.uint8))
                obj.swizzled = g.put(rng.integers(40, 64, n * k // 16, np.uint8))
                dst = g.alloc(padded * n * 2)
                gains = obj.prefill(g.put(x), dst, rows)
                scales = g.get(gains, rows, np.float32)
                self.assertGreater(scales[-1], 0)
                self.assertEqual(scales[0], scales[-1])
                y = g.get(dst, (rows, n), np.uint16)
                self.assertTrue(np.any(y[0, -512:]))
                np.testing.assert_array_equal(y[0], y[-1])
                # prefill left the row-major weights in repack. Losslessly
                # re-tile them and check the new short and long dispatches.
                scales_in = g.alloc(n * k // 16, zero=True)
                scales_out = g.alloc(n * k // 16)
                g.launch(
                    "reorder4",
                    n * k // 4096,
                    128,
                    obj.g.repack[0],
                    scales_in,
                    obj.w,
                    scales_out,
                    k,
                )
                obj.residual = obj.long = True
                for length in (17, 193, rows):
                    gains = obj(g.put(x[:length]), dst, length)
                    np.testing.assert_array_equal(
                        g.get(gains, length, np.float32), scales[:length]
                    )
                    np.testing.assert_array_equal(
                        g.get(dst, (length, n), np.uint16), y[:length]
                    )
        finally:
            lt.close()

    def test_fused_gain(self):
        # Explicitly materializing the scaled BF16 tensors must give the
        # same results down to the last bit, including partial query tiles.
        g = self.g
        n, cap = 19, 32
        rng = np.random.default_rng(318)
        scales = np.geomspace(0.003, 1.7, n).astype(np.float32)
        gains = g.put(scales)
        z, y = [bf(rng.normal(size=(n, width))) for width in (8704, 6656)]
        start = g.put(np.zeros(1, np.int32))
        trig = g.put(rng.normal(size=(n, 64, 2)).astype(np.float32))
        coef = g.put(rng.uniform(0.1, 2, 6656).astype(np.float32))
        residual = rng.normal(size=(n, 6656)).astype(np.float32)

        def run(fused, local):
            scale = gains if fused else P()
            src, proj = [
                g.put(v if fused else bf(fp(v) * scales[:, None])) for v in (z, y)
            ]
            q, out = g.alloc(n * 8192), g.alloc(n * 8192)
            buf, kv = g.alloc(cap * 1024), g.alloc(cap * 1024, zero=True)
            g.launch(
                "writekv", 9 * n, 128, src, q, kv, start, local, cap, trig, P(), scale
            )
            g.launch("panel_kv", 4, 256, kv, buf, start, cap, n, local)
            g.launch(
                "panels16", (8, 2, 1), 128, q, buf, out, start, local, n, src, scale
            )
            panel = g.get(out, (n, 4096), np.uint16)
            tmp = g.alloc(n * 32 * 132 * 4 * 4)
            g.launch(
                "local16" if local else "global16",
                (32, 2, 1),
                128,
                q,
                kv,
                tmp,
                start,
                cap,
                n,
                4,
            )
            g.launch("merge16", 32 * n, 128, tmp, src, out, 4, scale)
            r, x = g.put(residual), g.alloc(y.nbytes)
            g.launch("sandwich", n, 256, proj, r, coef, coef, x, P(), scale)
            return (
                panel,
                g.get(out, (n, 4096), np.uint16),
                g.get(kv, cap * 1024, np.uint8),
                g.get(x, y.shape, np.uint16),
                g.get(r, y.shape, np.float32),
            )

        for local in (0, 1):
            for expected, actual in zip(run(False, local), run(True, local)):
                np.testing.assert_array_equal(actual, expected)

    def test_grouped_attention(self):
        # The physical cache contains rejected siblings. Compare the grouped
        # operation with decoding each node on its own compacted ancestor path.
        from glimmer.nvfp4 import DECODE_SPLITS

        g, n, sp = self.g, 16, DECODE_SPLITS
        rng = np.random.default_rng(193)
        q, z = [bf(rng.normal(size=(n, d))) for d in (4096, 8704)]
        paths = [[0]]
        tree = np.zeros(272, np.int32)
        for i in range(n):
            if i:
                paths.append(paths[(i - 1) // 2] + [i])
            tree[i] = len(paths[i]) - 1
            tree[16 + 16 * i : 16 + 16 * i + len(paths[i])] = paths[i]
        layout = g.put(tree)
        tmp = g.alloc(n * 32 * sp * 132 * 4)
        out = g.alloc(n * 8192)

        def check_cache(local):
            cap = 2081
            start = cap - 5 if local else cap - n
            raw = rng.integers(0, 256, (cap, 256), np.uint8)
            scale = rng.integers(1, 68, (cap, 32), np.uint8)
            dense = bf(rng.normal(size=(cap, 512)))

            def upload(slots):
                if local:
                    return g.put(dense[slots])
                return g.put(np.concatenate((raw[slots].ravel(), scale[slots].ravel())))

            def run(query, gate, cache, pos, ancestors):
                rows = len(query)
                qp, zp, at = g.put(query), g.put(gate), g.put(np.array([pos], np.int32))
                g.launch(
                    "grouped_local" if local else "grouped_global",
                    (2, rows, sp // 4),
                    128,
                    qp,
                    cache,
                    tmp,
                    at,
                    cap,
                    rows,
                    sp,
                    ancestors,
                )
                g.launch("merge16", 32 * rows, 128, tmp, zp, out, sp, P())
                return g.get(out, (rows, 4096), np.uint16)

            slots = np.arange(cap)
            cache = upload(slots)
            actual = run(q, z, cache, start, layout)
            for row in (0, 1, 6, 14, 15):
                order = slots.copy()
                path = np.array(paths[row])
                order[(start + np.arange(len(path))) % cap] = (start + path) % cap
                ref = run(
                    q[row : row + 1],
                    z[row : row + 1],
                    upload(order),
                    start + len(path) - 1,
                    P(),
                )
                np.testing.assert_array_equal(actual[row], ref[0])
            g.launch(
                "local_keys" if local else "global_keys",
                (32, n, 1),
                128,
                g.put(q),
                cache,
                g.put(z),
                out,
                g.put(np.array([start], np.int32)),
                cap,
                layout,
            )
            scalar = fp(g.get(out, actual.shape, np.uint16))
            self.assertLess(
                np.linalg.norm(scalar - fp(actual)) / np.linalg.norm(scalar), 0.005
            )

        for local in (0, 1):
            with self.subTest(local=local):
                check_cache(local)

    def test_draft_gain(self):
        g = self.g
        rng = np.random.default_rng(309)
        for width in (2048, 6656):
            x = bf(rng.normal(size=(513, width)))
            scales = np.geomspace(0.01, 1.4, len(x)).astype(np.float32)
            y = g.put(x)
            g.launch("draft_gain", x.size // 512, 64, y, g.put(scales), width)
            np.testing.assert_array_equal(
                g.get(y, x.shape, np.uint16), bf(fp(x) * scales[:, None])
            )

    def test_expanded_tree_attention(self):
        # Replay the same graph after moving the prefix, with siblings at
        # the same rotary position but different physical KV slots.
        g, cap = self.g, 4117
        rng = np.random.default_rng(763)
        q, z = [g.put(bf(rng.normal(size=(16, d)))) for d in (4096, 8704)]
        data = rng.integers(0, 256, cap * 288, np.uint8)
        data[cap * 256 :] = rng.integers(1, 96, cap * 32, np.uint8)
        kv, buf = g.put(data), g.alloc(cap * 1024)
        out, start = g.alloc(16 * 8192), g.alloc(4)
        layout = np.zeros(272, np.int32)
        for row in range(1, 16):
            layout[row] = 1
            layout[16 + row * 16 + 1] = row
        tree = g.put(layout)

        def expand():
            g.launch("expand_kv", 1024, 256, kv, buf, start, cap, 16)
            g.launch(
                "expanded_keys", (32, 16, 1), 128, q, buf, z, out, start, cap, tree
            )

        for offset in (0, 2037, cap - 16):
            g.put(np.array([offset], np.int32), start)
            g.launch("global_keys", (32, 16, 1), 128, q, kv, z, out, start, cap, tree)
            expected = g.get(out, (16, 4096), np.uint16)
            g.replay("expand_tree", expand)
            np.testing.assert_array_equal(
                g.get(out, expected.shape, np.uint16), expected
            )

    def test_fused_swiglu(self):
        g = self.g
        m, k = 129, 19968
        x = g.put(bf(np.random.default_rng(775).normal(size=(m, k * 2))))
        dst = g.alloc(m * k * 2)
        scale = g.put(np.array([0.03125], np.float32))
        g.launch("swiglu", m * k // 256, 256, x, dst)
        codes, sc = g.alloc(256 * k // 2), g.alloc(256 * k // 16)

        def encode(inp, mode):
            g.launch(
                "encode_lt", 256 * k // 2048, 128, inp, codes, sc, scale, m, k, mode
            )
            return g.get(codes, (256, k // 2), np.uint8), g.get(
                sc, (256, k // 16), np.uint8
            )

        expected = encode(dst, 0)
        actual = encode(x, 2)
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

    def test_cache(self):
        g = self.g
        rng = np.random.default_rng(80)
        for local in [0, 1]:
            n, capacity = 19, 2080
            pos = capacity - 7 if local else 0
            z = bf(rng.normal(size=(n, 8704)))
            trig = np.zeros((pos + n, 64, 2), np.float32)
            trig[:, :, 0] = 1
            start, data = g.put(np.array([pos], np.int32)), g.put(z)
            kv = g.alloc(capacity * (1024 if local else 288), zero=True)
            q, out = g.alloc(n * 8192), g.alloc(n * 8192)
            g.launch(
                "writekv",
                n * 9,
                128,
                data,
                q,
                kv,
                start,
                local,
                capacity,
                g.put(trig),
                P(),
                P(),
            )
            g.launch(
                "attend",
                (32, n, 1),
                256,
                q,
                kv,
                data,
                out,
                start,
                local,
                capacity,
                0,
                P(),
            )
            query = fp(g.get(q, (n, 32, 128), np.uint16))
            actual = fp(g.get(out, (n, 32, 128), np.uint16))
            # Exercise the last partial query tile and a wrapped local ring.
            tmp = g.alloc(n * 32 * 132 * 4 * 4)
            g.launch(
                "local16" if local else "global16",
                (32, 2, 1),
                128,
                q,
                kv,
                tmp,
                start,
                capacity,
                n,
                4,
            )
            g.launch("merge16", 32 * n, 128, tmp, data, out, 4, P())
            tiled = fp(g.get(out, (n, 32, 128), np.uint16))
            self.assertLess(
                np.linalg.norm(tiled - actual) / np.linalg.norm(actual), 0.004
            )
            g.launch(
                "local_keys" if local else "global_keys",
                (32, n, 1),
                128,
                q,
                kv,
                data,
                out,
                start,
                capacity,
                P(),
            )
            keys = fp(g.get(out, (n, 32, 128), np.uint16))
            self.assertLess(
                np.linalg.norm(keys - actual) / np.linalg.norm(actual), 0.001
            )
            buf = g.alloc(((capacity + 15) // 16) * 16 * 1024)
            g.launch(
                "panel_kv",
                2 * ((capacity + 15) // 16),
                256,
                kv,
                buf,
                start,
                capacity,
                n,
                local,
            )
            g.launch(
                "panels16", (8, 2, 1), 128, q, buf, out, start, local, n, data, P()
            )
            batched = fp(g.get(out, (n, 32, 128), np.uint16))
            self.assertLess(
                np.linalg.norm(batched - actual) / np.linalg.norm(actual), 0.004
            )
            raw = fp(z)

            def norm(x):
                return x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-5)

            np.testing.assert_allclose(
                query,
                norm(raw[:, :4096].reshape(n, 32, 128)) * 3.87,
                atol=0.0001,
                rtol=0.005,
            )
            if local:
                cache = fp(g.get(kv, (capacity, 4, 128), np.uint16))
            else:
                buf = g.get(kv, (capacity * 288,), np.uint8)
                cache = decode(
                    buf[: capacity * 256].reshape(capacity, -1),
                    buf[capacity * 256 :].reshape(capacity, -1),
                ).reshape(capacity, 4, 128)
            for i in [0, 7, 18]:
                ix = np.arange(max(0, pos + i - 2047), pos + i + 1) % capacity
                for head in [0, 17]:
                    score = cache[ix, head // 16] @ query[i, head] / np.sqrt(128)
                    prob = np.exp(score - score.max())
                    gate = raw[i, 4608 + head * 128 : 4608 + (head + 1) * 128]
                    ref = (
                        (prob / prob.sum())
                        @ cache[ix, head // 16 + 2]
                        / (1 + np.exp(-gate))
                    )
                    np.testing.assert_allclose(
                        actual[i, head], ref, rtol=0.005, atol=0.0001
                    )

    def test_draft_attention(self):
        g = self.g
        rng = np.random.default_rng(672)
        q = g.put(bf(rng.normal(size=(16, 4096))))
        kv = g.put(bf(rng.normal(size=(2048, 2048))))
        start = g.put(np.array([321], np.int32))
        tmp = g.alloc(16 * 32 * 132 * 4 * 16)
        dst = g.alloc(16 * 8192)
        g.launch("attend", (32, 16, 1), 256, q, kv, P(), dst, start, 1, 2048, 1, P())
        ref = fp(g.get(dst, (16, 4096), np.uint16))
        g.launch("draft16", (32, 1, 4), 128, q, kv, tmp, start, 2048, 16, 16)
        g.launch("merge16", 512, 128, tmp, P(), dst, 16, P())
        result = fp(g.get(dst, (16, 4096), np.uint16))
        self.assertLess(np.linalg.norm(result - ref) / np.linalg.norm(ref), 0.004)

    def test_parallel_greedy(self):
        g = self.g
        logits = np.random.default_rng(10).normal(size=(16, 202048)).astype(np.float32)
        logits[0, :] = -1
        logits[0, [7, 55296, 202047]] = [-0.0, 0.0, 0.0]
        logits[1, -1] = 99
        logits[2, [0, 16384]] = 11
        logits[3, [1023, 1024]] = [10, 10.0001]
        parts, dst = g.alloc(16 * 64 * 8), g.alloc(16 * 4)
        for rows in (1, 16):
            g.launch("greedy_parts", (64, rows, 1), 256, g.put(logits), parts)
            g.launch("greedy", rows, 32, parts, dst)
            np.testing.assert_array_equal(
                g.get(dst, (rows,), np.int32), logits[:rows].argmax(1)
            )

    def test_partial_residual_tiles(self):
        g = self.g
        rng = np.random.default_rng(18)
        k = 512
        q, qs = g.alloc(16 * k), g.alloc(2 * k)

        def pack(data, gated):
            g.launch(
                "residual_pack", k // 128, 128, g.put(data), q, qs, k, gated, len(data)
            )
            return g.get(q, 16 * k, np.uint8), g.get(qs, 2 * k, np.uint8)

        for rows in (1, 7, 15):
            for gated in (0, 1):
                src = bf(rng.normal(size=(rows, k * (1 + gated))))
                padded = np.pad(src, ((0, 16 - rows), (0, 0)), mode="edge")
                for a, b in zip(pack(src, gated), pack(padded, gated)):
                    np.testing.assert_array_equal(a, b)

    def test_draft_residual(self):
        g = self.g
        rng = np.random.default_rng(807)
        n, k = 128, 512
        w = rng.integers(0, 256, (n, k // 2), np.uint8)
        s = rng.integers(32, 65, (n, k // 16), np.uint8)
        mult = np.linspace(0.001, 0.002, n, dtype=np.float32)
        a = g.put(mult)
        pw, ps = g.alloc(w.nbytes), g.alloc(s.nbytes)
        g.launch("reorder4", n * k // 4096, 128, g.put(w), g.put(s), pw, ps, k)
        q, qs, dst = g.alloc(16 * k), g.alloc(2 * k), g.alloc(16 * n * 2)
        for gated in (0, 1):
            src = bf(rng.normal(size=(16, k * (1 + gated))))
            src[0].fill(0)
            x = fp(src)
            if gated:
                gate, up = np.split(x, 2, axis=1)
                x = gate * up / (1 + np.exp(-gate))
            ref = (x @ decode(w, s).T) * mult
            g.launch("residual_pack", k // 128, 128, g.put(src), q, qs, k, gated, 16)
            for split in (1, 4):
                g.launch(
                    f"residual4_{split}",
                    n * split // 64,
                    128,
                    pw,
                    ps,
                    q,
                    qs,
                    a,
                    dst,
                    n,
                    k,
                )
                result = fp(g.get(dst, (16, n), np.uint16))
                np.testing.assert_array_equal(result[0], 0)
                self.assertLess(
                    np.linalg.norm(result - ref) / np.linalg.norm(ref), 0.02
                )
                if split == 1:
                    scores = g.alloc(16 * n * 4)
                    g.launch(
                        "draft_logits", n // 64, 128, pw, ps, q, qs, a, scores, n, k
                    )
                    logits = g.get(scores, (16, n), np.float32)
                    np.testing.assert_array_equal(fp(bf(logits)), result)
                    self.assertTrue(np.any(logits != result))

    def test_shortlist(self):
        g = self.g
        rng = np.random.default_rng(289)
        logits = rng.normal(size=(16, 202048)).astype(np.float32)
        logits[1, :3] = [10, 10.0001, 10]
        logits[2].fill(-1)
        logits[2, :2] = [-0.0, 0.0]
        # The winning keys can all come from a single partition and warp.
        logits[3, 64:80] = 100
        raw = g.put(logits)
        tmp, top = g.alloc(15 * 1024 * 8), g.alloc(15 * 16 * 4)
        g.launch("shortlist", (64, 15, 1), 256, raw, tmp, top, 0)
        g.launch("shortlist", (1, 15, 1), 256, raw, tmp, top, 1)
        actual = g.get(top, (15, 16), np.int32)
        expected = np.argsort(-logits[1:], axis=1, kind="stable")[:, :16]
        np.testing.assert_array_equal(actual, expected)
        # A predecessor-dependent edge must override the first logit.
        choices = np.tile(np.arange(16, dtype=np.int32), (15, 1))
        codes = bf(np.eye(16, 256))
        zeros = g.alloc(16 * 202048 * 4, zero=True)
        result = g.alloc(16 * 4)
        g.launch(
            "choose",
            1,
            512,
            zeros,
            g.put(choices),
            g.put(np.array([7], np.int32)),
            g.put(bf(np.ones((16, 256)))),
            g.put(codes),
            g.put(codes),
            result,
        )
        np.testing.assert_array_equal(g.get(result, 16, np.int32), np.full(16, 7))

    def test_draft_projection(self):
        g = self.g
        rng = np.random.default_rng(48)
        x = bf(rng.normal(size=(16, 6656)))
        w = bf(rng.normal(size=(256, 6656)))
        dst = g.alloc(16 * 256 * 2)
        from glimmer.nvfp4_draft import dense_weights

        p = g.alloc(x.nbytes)
        g.launch("interleave16", 6656 // 64, 128, g.put(x), p, 16, 6656)
        g.launch("dense16", 32, 128, g.put(dense_weights(w)), p, dst, 256)
        np.testing.assert_allclose(
            fp(g.get(dst, (16, 256), np.uint16)),
            fp(x) @ fp(w).T,
            rtol=0.005,
            atol=0.0005,
        )

    def test_commit_across_ring_boundary(self):
        # 32 slots for the local cache, 80 for global keys/scales.
        g = self.g
        rng = np.random.default_rng(28)
        path = np.array([0, 2, 3, 7, 12, 15], np.int32)

        def data(shape):
            return rng.integers(0, 2**32, shape, dtype=np.uint32)

        local = data((39, 32, 256))
        glob = data((13, 80 * 72))
        taps = data((16, 16640))
        lp, gp, tp = (g.put(x) for x in (local, glob, taps))
        ptrs = [
            gp.value + i // 4 * 80 * 288
            if i % 4 == 3
            else lp.value + (i - i // 4) * 32 * 1024
            for i in range(52)
        ]
        pos = 29
        g.launch(
            "compact_path",
            117,
            256,
            g.put(np.array(ptrs, np.uint64)),
            tp,
            g.put(np.array([pos], np.int32)),
            g.put(path),
            len(path),
            32,
            80,
        )
        local[:, (pos + np.arange(len(path))) % 32] = local[:, (pos + path) % 32]
        for buf in (
            glob[:, : 80 * 64].reshape(13, 80, 64),
            glob[:, 80 * 64 :].reshape(13, 80, 8),
        ):
            buf[:, pos : pos + len(path)] = buf[:, pos + path]
        taps[: len(path)] = taps[path]
        for original, ptr in ((local, lp), (glob, gp), (taps, tp)):
            np.testing.assert_array_equal(
                g.get(ptr, original.shape, np.uint32), original
            )

    def test_draft_suffix(self):
        # Dropping unused prefix rows must keep the absolute rotary phases
        # and the physical ring slots of every retained key and value.
        g = self.g
        rng = np.random.default_rng(122)
        start, n, cap, skip = 3073, 4608, 6656, 2560
        raw = bf(rng.normal(size=(n, 2048)).astype(np.float32))
        phase = rng.normal(size=(start + n, 64)).astype(np.float32)
        trig = g.put(np.stack((np.cos(phase), np.sin(phase)), -1))
        kw = g.put(np.ones(128, np.float32))
        pos = g.put(np.array([start], np.int32))

        def run(offset):
            cache = g.alloc(cap * 4096, zero=True)
            g.launch(
                "draftkv",
                (8, n - offset, 1),
                64,
                g.put(raw[offset:]),
                P(),
                cache,
                P(),
                kw,
                trig,
                pos,
                cap,
                offset + 1,
            )
            return g.get(cache, (cap, 2048), np.uint16)

        full, tail = run(0), run(skip)
        slots = (start + np.arange(skip, n)) % cap
        np.testing.assert_array_equal(full[slots], tail[slots])
        self.assertFalse(tail[(start + skip - 1) % cap].any())

    def test_follow_up_reuse(self):
        from types import SimpleNamespace

        from glimmer.nvfp4 import STOP, Engine

        e = Engine.__new__(Engine)
        e.native_attention = True
        e.ctx = 262144
        e.chunk = 4608
        e.layers = [SimpleNamespace(cap=6656)]
        e.g = SimpleNamespace(sync=lambda: None, allocated=0)
        e.run = lambda ids, pos, last: [STOP[0]] if last else []
        commits = []
        e.draft = SimpleNamespace(
            head=None, commit=lambda n, skip: commits.append((n, skip))
        )
        e.clear_prefix()
        prompt = list(range(8175))
        e.generate(prompt, 1, reuse=True)
        self.assertEqual(commits, [(2048, 1519)])
        self.assertEqual(e.draft_floor, 6127)
        _, stats = e.generate(prompt + [12, 13, 14], 1, reuse=True)
        self.assertEqual(stats["cached"], 8175)
        self.assertEqual(commits[-1], (3, 0))
        self.assertEqual(e.prefix_length(prompt[:8100]), 0)
        self.assertEqual(e.prefix_length(prompt + [12, 13, 14, 15]), 8178)

    def test_prefix_guard(self):
        from types import SimpleNamespace

        from glimmer.nvfp4 import Engine

        engine = Engine.__new__(Engine)
        engine.clear_prefix()
        engine.draft = None
        engine.layers = [SimpleNamespace(cap=4096)]
        engine.previous = tuple(range(6000))
        engine.written = 6014
        self.assertEqual(engine.prefix_length(list(range(5900))), 5899)
        self.assertEqual(engine.prefix_length(list(range(3200))), 0)
        engine.draft_floor = 3952
        self.assertEqual(engine.prefix_length(list(range(5900))), 0)
        self.assertEqual(engine.prefix_length(list(range(6001))), 6000)
        engine.clear_prefix()
        self.assertEqual(engine.prefix_length(list(range(5900))), 0)

    def test_roundtrip(self):
        g = self.g
        rng = np.random.default_rng(40)
        w = rng.integers(0, 256, (256, 64), np.uint8)
        s = rng.integers(1, 127, (256, 8), np.uint8)
        w[:, ::8] |= 7
        one = g.put(np.ones(256, np.float32))
        dest = g.alloc(2 * 256 * 128)
        g.launch("unpack4", 16, 128, g.put(w), g.put(s), one, dest, s.size, 8)
        np.testing.assert_array_equal(
            fp(g.get(dest, (256, 128), np.uint16)), decode(w, s)
        )
        pw, ps = g.alloc(w.size), g.alloc(s.size)
        g.launch("encode4", 16, 128, dest, pw, ps, one, 256, 8, 256, 0)
        np.testing.assert_array_equal(
            decode(g.get(pw, w.shape, np.uint8), g.get(ps, s.shape, np.uint8)),
            decode(w, s),
        )


if __name__ == "__main__":
    unittest.main()
