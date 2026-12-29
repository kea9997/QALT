"""INT4 serving tests with scripted target rows, no model weights or CUDA context."""

import base64
import importlib.util
import io
import json
import os
import sys
import threading
import time
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from glimmer import __version__, dashboard, sm86_warm, smart_unload
from glimmer import local_api as api
from glimmer import sm86_engine as sm
from glimmer.nvfp4 import _FINAL, _SELF, STOP, AnswerBudget, Sampler
from glimmer.selective_prefill import SelectivePrefillConfig
from glimmer.vision import IMAGE_TOKEN_ID

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_KERNELS_SO = Path("glimmer/kernels.so").is_file()
if HAS_TORCH:
    import torch

if HAS_TORCH and HAS_KERNELS_SO:
    from glimmer.draft import Proposer


class Draft:
    def __init__(self):
        self.resets = []
        self.rows = {}
        self.proposals = 0
        self.origin = 0

    def reset_window(self, begin):
        self.origin = begin // 4096 * 4096
        self.resets.append(begin)
        self.rows.clear()

    def flush(self, taps, begin, pos):
        if pos + 16 > self.origin + 8192:
            self.origin += 4096
        self.rows.update(zip(range(begin, pos), taps[0].flatten().tolist()))

    def propose(self, taps, begin, pos, anchor):
        self.proposals += 1
        self.flush(taps, begin, pos)
        return anchor


class Target:
    def __init__(self, assistant=False):
        self.draft = Draft() if assistant else None
        self.stages = [SimpleNamespace(graphs={"dummy": 1})]
        self.calls = []
        self.tokens = iter(())

    def run(self, ids, offset, **kw):
        self.calls.append((list(ids), offset, kw))
        taps = [torch.tensor(ids).reshape(-1, 1)] if self.draft else []
        if kw.get("skip_head"):
            return None, taps
        token = next(self.tokens, STOP[0])
        result = token if isinstance(token, list) else [token]
        if kw.get("return_logits"):
            # Keep the full vocabulary for STOP and grammar masking.
            logits = torch.full((len(result), 202048), -100.0)
            logits[:, 7] = 10
            for i, value in enumerate(result):
                logits[i, value] = 100
            result = logits
        return result, taps


def fitted(anchor, history, filled, temp):
    assert history[filled - 1].item() == anchor
    return [anchor, 999, 21, 22] + [999] * 12, [0] * 32, {(0, 21): 2, (2, 22): 3}


def compact(stages, taps, path, pos):
    return [x[path] for x in taps]


class EngineTests(unittest.TestCase):
    def setUp(self):
        if not (HAS_TORCH and HAS_KERNELS_SO):
            # Scripted targets need no native operators. Keep the tensor-free
            # paths runnable even when the torch package is absent.
            self.enterContext(
                patch.object(sm, "local_capacity", return_value=4096, create=True)
            )
            self.enterContext(
                patch.object(sm, "tree", Mock(commit=compact), create=True)
            )
        if not HAS_TORCH:
            gpu = Mock()
            gpu.cuda.is_available.return_value = False
            self.enterContext(patch.object(sm, "torch", gpu, create=True))

    def engine(self, tokens=(), assistant=False, **kw):
        self.target = Target(assistant)
        self.target.tokens = iter(tokens)
        with patch.object(sm, "Glimmer", return_value=self.target) as ctor:
            engine = sm.Sm86Engine("dummy", assistant="a" if assistant else None, **kw)
        self.ctor = ctor
        return engine

    def test_constructor_and_close(self):
        e = self.engine(assistant=True)
        self.ctor.assert_called_once_with(
            "dummy",
            ctx=262144,
            devices=(1,),
            chunk=2048,
            graphs=True,
            assistant="a",
            pipeline=False,
            parallel=False,
            prefill_cache=False,
            kv_mode=sm.sm86_kv.mode(),
        )
        self.assertEqual(e.local_cap, 4096)
        self.assertEqual(tuple(e.decode_options), (True, True, True, True, 0))
        stage = e.inner.stages[0]
        with (
            patch.object(sm.torch.cuda, "device", return_value=nullcontext()) as device,
            patch.object(sm.torch.cuda, "mem_get_info", return_value=(55, 100)) as free,
            patch.object(sm.torch.cuda, "empty_cache") as empty,
            patch.object(sm.gc, "collect") as collect,
        ):
            self.assertEqual(e.g.free_memory(), 55)
            free.assert_called_once_with(1)
            e.g.close()
            e.g.close()
            empty.assert_called_once()
            collect.assert_called_once()
            device.assert_called_once_with(1)
        self.assertIsNone(e.inner)
        self.assertIsNone(self.target.draft)
        self.assertFalse(stage.graphs)
        self.assertFalse(self.target.stages)

    def test_prefill_offset_and_short_recompute(self):
        e = self.engine(chunk=40)
        ids = list(range(100))
        e.generate(ids, 1, reuse=True)
        self.assertEqual(
            [(i, k.get("skip_head", False)) for _, i, k in self.target.calls],
            [(0, True), (40, True), (80, False)],
        )
        seen = []
        _, stats = e.generate(ids, 1, reuse=True, on_prefix=seen.append)
        self.assertEqual(seen, [35])
        self.assertEqual(stats["cached"], 35)
        self.assertEqual(self.target.calls[3][:2], (ids[35:75], 35))
        self.assertEqual(e.generate(ids, 1, reuse=True, concise=True)[1]["cached"], 99)
        e.clear_prefix()
        self.assertEqual((e.previous, e.written, e.draft_floor), ((), 0, 0))

    def test_image_chunks_and_no_prefix_reuse(self):
        e = self.engine([7, 7, STOP[0]], chunk=2)
        ids = [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2, 3, 4, IMAGE_TOKEN_ID]
        e.generate(ids, 1, reuse=True, concise=True)
        self.target.calls.clear()
        e.host_prefix = Mock()
        e.host_prefix.save.return_value = 64
        seen = []
        images = [object(), object()]
        with (
            patch(
                "glimmer.vision_sm86.encode_images", return_value=[11, 12, 13]
            ) as encode,
            patch.object(sm, "select_prompt_tokens") as select,
        ):
            out, stats = e.generate(
                ids,
                2,
                images=images,
                reuse=True,
                concise=True,
                on_prefix=seen.append,
                selective_prefill=SimpleNamespace(enabled=True),
            )
        encode.assert_called_once_with(Path("dummy"), images, 1)
        select.assert_not_called()
        e.host_prefix.save.assert_called_once_with(e)
        e.host_prefix.maybe_restore.assert_not_called()
        self.assertEqual((stats["host_action"], stats["host_bytes"]), ("save", 64))
        self.assertEqual((seen, stats["cached"], e.previous), ([0], 0, ()))
        self.assertEqual(out, [7, STOP[0]])
        self.assertEqual(
            [kw["image_embeds"] for _, _, kw in self.target.calls[:-1]],
            [[11], [12], None, [13]],
        )
        decode = self.target.calls[-1][2]
        self.assertTrue(decode["decode"])
        self.assertNotIn("image_embeds", decode)
        with (
            patch("glimmer.vision_sm86.encode_images", return_value=[11]),
            self.assertRaisesRegex(ValueError, "Image token count"),
        ):
            e.generate(ids, 1, images=images)

    def test_image_storage_released_before_decode(self):
        e = self.engine()
        refs = []

        def encode(*args):
            rows = np.ones((2, 6656), dtype=np.float32)
            refs.append(weakref.ref(rows))
            return rows

        def run(ids, pos, **kwargs):
            if kwargs.get("decode"):
                self.assertIsNone(refs[0]())
                return [STOP[0]], []
            return [7], []

        self.target.run = run
        with patch("glimmer.vision_sm86.encode_images", encode):
            out, _ = e.generate([IMAGE_TOKEN_ID] * 2, 2, images=[object()])
        self.assertEqual(out, [7, STOP[0]])

    @unittest.skipUnless(HAS_TORCH and HAS_KERNELS_SO, "Requires engine import")
    def test_image_residual_scatter_and_graph_guard(self):
        from glimmer import engine

        inner = object.__new__(engine.Glimmer)
        stage = object.__new__(engine.Stage)
        inner.ctx, inner.devices, inner.stages, inner.graphs = (
            32,
            ("cpu",),
            [stage],
            True,
        )
        stage.first = stage.last = True
        stage.local_cap, stage.dev, stage.taps, stage.trig = 32, "cpu", False, None
        stage.embed = lambda ids: torch.zeros(len(ids), 6656)
        stage.layers = [Mock(i=0, pre=1)]
        ids = [IMAGE_TOKEN_ID, 1, IMAGE_TOKEN_ID]
        rows = torch.tensor([2, 3], dtype=torch.half)[:, None].expand(2, 6656)
        with (
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(engine, "rms", side_effect=lambda r: r),
        ):
            r, _ = inner.run(ids, 0, skip_head=True, image_embeds=rows)
            self.assertEqual(r.dtype, torch.float32)
            self.assertTrue(torch.equal(r[[0, 2]], rows.float()))
            self.assertFalse(r[1].any())
            with self.assertRaisesRegex(ValueError, "Image token count"):
                inner.run(ids, 0, skip_head=True, image_embeds=rows[:1])
            with self.assertRaisesRegex(ValueError, "prefill"):
                inner.run(ids, 0, decode=True, image_embeds=rows)

    def test_warm_snapshot_mismatch_uses_cold_loader(self):
        snapshot = Mock()
        snapshot.matches.return_value = False
        e = self.engine(assistant=True, warm_snapshot=snapshot)
        snapshot.matches.assert_called_once_with("dummy", "a", 262144, 2048, 1)
        snapshot.build_inner.assert_not_called()
        self.assertEqual(e.assistant_path, Path("a"))
        self.ctor.assert_called_once()

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_trailing_window_rewind_and_disabled_draft(self):
        e = self.engine([6, 7, STOP[0]], assistant=True)
        ids = list(range(7500))
        e.generate(ids, 4, reuse=True, draft_mode="off")
        d = self.target.draft
        self.assertEqual(d.resets, [5452])
        self.assertEqual(e.draft_floor, 5452)
        self.assertEqual(list(d.rows.values()), ids[-2048:] + [6, 7])
        _, stats = e.generate(ids + [6, 7] + [4] * 800, 2, reuse=True)
        self.assertEqual(stats["cached"], 7502)
        self.assertEqual(d.resets, [5452])
        self.assertEqual(d.origin, 4096)
        self.assertEqual(d.rows[8301], 4)
        self.assertEqual(e.generate(ids[:7000], 1, reuse=True)[1]["cached"], 0)
        self.target.draft = Draft()
        self.assertEqual(e.generate(ids, 1, reuse=True)[1]["cached"], 0)

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_assistant_slide_floor_on_reuse(self):
        e = self.engine(assistant=True)
        ids = [3] * 6100
        e.generate(ids, 1, reuse=True)
        self.assertEqual(e.draft_floor, 4052)
        more = ids + [5] * 1200
        e.generate(more, 1, reuse=True)
        e.generate(more + [6] * 1000, 1, reuse=True)
        self.assertEqual(e.draft_floor, 4096)
        self.assertEqual(e.prefix_length(ids + [7]), 0)

    @unittest.skipUnless(HAS_TORCH and HAS_KERNELS_SO, "Requires torch and kernels.so")
    def test_real_flush_slices_padding_and_slides(self):
        d = Proposer.__new__(Proposer)
        d.d, d.origin = "cpu", 0
        d.bias = torch.zeros(1, dtype=torch.long)
        d.cache = torch.arange(8192).view(1, 1, -1)
        d.commit = Mock()
        with patch.object(torch.cuda, "device", return_value=nullcontext()):
            d.flush([torch.arange(16).view(-1, 1)], 8180, 8182)
        features, positions = d.commit.call_args.args
        self.assertEqual(features.tolist(), [[0], [1]])
        self.assertEqual(positions.tolist(), [8180, 8181])
        self.assertEqual(d.cache[0, 0, 0].item(), 4096)
        self.assertEqual(d.bias.item(), 4096)

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_tree_commit_is_clipped_before_kv_and_taps(self):
        for limit, row, expected in [
            (3, [21, 0, 22, 23], [20, 21, 22]),
            (8, [21, 0, STOP[0], 23], [20, 21, STOP[0]]),
        ]:
            e = self.engine([20, row], assistant=True)
            with (
                patch.object(sm.tree, "fitted", side_effect=fitted),
                patch.object(sm.tree, "commit", side_effect=compact) as move,
            ):
                out, stats = e.generate([2] * 80, limit, reuse=True)
            self.assertEqual(out, expected)
            self.assertEqual(move.call_args.args[2], [0, 2])
            self.assertEqual(e.previous, (2,) * 80 + (20, 21))
            self.assertEqual(list(e.inner.draft.rows.values()), list(e.previous))
            self.assertEqual(
                (stats["accepted"], stats["proposed"], e.written), (1, 15, 96)
            )

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_sampling_temperature_history_and_stopping(self):
        for temp, expected in [(0.35, 1.2), (0.75, 1.2), (0.8, 1.0)]:
            e = self.engine([20, [21, 0, 22, 23]], assistant=True)
            sampling = Sampler(temperature=temp, seed=11, top_k=1)
            with (
                patch.object(sm.tree, "fitted", side_effect=fitted) as select,
                patch.object(sm.tree, "commit", side_effect=compact),
            ):
                out, stats = e.generate(
                    [2] * 80,
                    10,
                    sampling=sampling,
                    stop_when=lambda o: len(o) >= 3,
                    draft_mode="on",
                )
            self.assertEqual(out, [20, 21, 22, 23])
            self.assertEqual(stats["steps"], 1)
            self.assertEqual(select.call_args.kwargs["temp"], expected)
            self.assertEqual(self.target.calls[-1][2]["recent"], [20])
            self.assertIs(self.target.calls[-1][2]["sampling"], sampling)

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_policy_pause_and_resume(self):
        e = self.engine(range(100, 150), assistant=True)
        with patch.object(sm.tree, "fitted", side_effect=fitted):
            out, stats = e.generate([4] * 100, 32, reuse=True)
        self.assertEqual((stats["draft_pauses"], stats["draft_paused_steps"]), (1, 8))
        self.assertEqual(stats["tail_steps"], 1)
        self.assertEqual(e.inner.draft.proposals, 22)
        self.assertEqual(list(e.inner.draft.rows.values()), [4] * 100 + out[:-1])

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_budget_and_transition(self):
        self.assertEqual(AnswerBudget(131072, False).hard, 131072 - 4096)
        e = self.engine([*_SELF, *range(100, 113), 33, STOP[1]], assistant=True)
        blocks = []
        out, stats = e.generate(
            [1] * 80,
            32,
            reuse=True,
            draft_mode="off",
            on_tokens=lambda o: blocks.append(o.copy()),
        )
        self.assertEqual(stats["answer_transition"], 16)
        self.assertEqual(out[16:], [*_FINAL, 33, STOP[1]])
        self.assertEqual(self.target.calls[-2][:2], ([112, *_FINAL], 95))
        self.assertEqual(blocks[-2], out[:-1])
        self.assertEqual(e.written, len(e.previous))
        self.assertEqual(list(e.inner.draft.rows.values()), list(e.previous))

    def test_private_recovery_and_public_breakers(self):
        for loop in [[99] * 5, [54, 55] * 12]:
            e = self.engine([*_SELF, *loop, 123, STOP[0]])
            out, stats = e.generate([1], 90, max_repeat_token=5)
            self.assertTrue(stats["phrase_recovered"])
            self.assertFalse(stats["repeat_breaker"])
            self.assertEqual(out[-8:], [*_FINAL, 123, STOP[0]])
            for prefix, tools in [([*_SELF, *_FINAL], False), (list(_SELF), True)]:
                e = self.engine(prefix + loop + [123])
                out, stats = e.generate([1], 90, tools=tools, max_repeat_token=5)
                self.assertTrue(stats["repeat_breaker"])
                self.assertEqual(out, prefix + loop)

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_numeric_mask_and_tools(self):
        prompt = [1, 200008, 200022, 140680, 328, 76976, 200023]
        for tools in (True, False):
            e = self.engine([777, STOP[0]])
            tok = Mock()
            tok.decode.return_value = "<|start|>user<|message|>return only the number"
            e.number_vocab = tok, frozenset({7, 8})
            out, stats = e.generate(prompt, 5, tools=tools)
            self.assertEqual(out, [777 if tools else 7, STOP[0]])
            self.assertEqual(stats["constrained_steps"], int(not tools))

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_numeric_tree_masks_selected_row_only(self):
        prompt = [1] * 80 + [200008, 200022, 140680, 328, 76976, 200023]
        e = self.engine([7, [21, 0, 777, 9]], assistant=True)
        tok = Mock()
        tok.decode.return_value = "<|start|>user<|message|>return only the number"
        e.number_vocab = tok, frozenset({7, 21})
        stage = e.inner.stages[0]
        stage.prepare_sampling = Mock()
        stage.sample_bufs = Mock()
        stage.sample_bufs.finish.return_value = torch.tensor([21, 0, 777, 9])
        sampler = Sampler(seed=12, top_k=1)
        with (
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(sm.tree, "fitted", side_effect=fitted),
            patch.object(sm.tree, "commit", side_effect=compact) as move,
        ):
            out, stats = e.generate(prompt, 3, sampling=sampler, reuse=True)
        self.assertEqual(out, [7, 21, 7])
        self.assertEqual(stats["constrained_steps"], 1)
        self.assertEqual(move.call_args.args[2], [0, 2])
        stage.prepare_sampling.assert_called_once_with(sampler, [7])

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_full_context_boundary_and_stop_preservation(self):
        e = self.engine([4, 5, STOP[1]], assistant=True)
        out, stats = e.generate([2] * (262144 - 3), 3, reuse=True)
        self.assertEqual(e.written, 262143)
        self.assertEqual(out, [4, 5, STOP[1]])
        self.assertEqual(stats["proposed"], 0)
        self.assertEqual(e.draft_floor, 262141 - 2048)
        with self.assertRaises(ValueError):
            e.generate([2] * 262144, 1, reuse=True)
        s = Sampler(seed=7)
        with patch.object(s, "select") as select:
            self.assertEqual(e.generate([2], 5, sampling=s)[0], [STOP[0]])
            select.assert_not_called()

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_budget_clips_tree_and_updates_fitted_history(self):
        e = self.engine(
            [*_SELF, *range(101, 113), [21, 0, 22, 23], 33, STOP[0]], assistant=True
        )
        with (
            patch.object(sm.tree, "fitted", side_effect=fitted),
            patch.object(sm.tree, "commit", side_effect=compact) as move,
        ):
            out, stats = e.generate([2] * 80, 32, reuse=True)
        self.assertEqual(stats["answer_transition"], 16)
        self.assertEqual(out[15:], [21, *_FINAL, 33, STOP[0]])
        self.assertEqual(move.call_args_list[-2].args[2], [0])
        self.assertEqual(list(e.inner.draft.rows.values()), list(e.previous))

    def test_selective_and_exception_invalidation(self):
        e = self.engine()
        cfg = SelectivePrefillConfig(True, 1000, 512, 128, 128, 128, 64)
        _, stats = e.generate(list(range(2000)), 1, selective_prefill=cfg, reuse=True)
        self.assertTrue(stats["selective_prefill"])
        self.assertLess(stats["prompt"], 2000)
        for exc, kw in [
            (ValueError, {"images": [1]}),
            (ValueError, {"draft_mode": "invalid"}),
            (OSError, {"on_tokens": Mock(side_effect=OSError)}),
        ]:
            e.generate([1] * 100, 1, reuse=True)
            with self.assertRaises(exc):
                e.generate([1] * 100, 2, reuse=True, **kw)
            self.assertEqual((e.written, e.previous), (0, ()))


class RuntimeTests(unittest.TestCase):
    def test_missing_backend_fails_at_construction(self):
        if not (HAS_TORCH and HAS_KERNELS_SO):
            with self.assertRaisesRegex(RuntimeError, "torch.*kernels.so"):
                sm.Sm86Engine("dummy")
        else:
            self.assertIsNotNone(sm.Glimmer)

    def test_cli_key_validation_and_lazy_default(self):
        argv = ["glimmer.local_api", "--backend", "nvfp4"]
        with (
            patch.object(sys, "argv", argv),
            patch.dict(os.environ, {}, clear=True),
            patch.object(api, "LocalServer") as server,
            patch.object(api, "Runtime") as runtime,
            patch.object(api, "SmartUnloadMonitor"),
            patch.object(sys, "stderr"),
        ):
            for key in ("", "x" * 23, "é" * 24):
                os.environ["QALT_API_KEY"] = key
                with self.assertRaises(SystemExit):
                    api.main()
            server.assert_not_called()
            os.environ["QALT_API_KEY"] = "x" * 24
            api.main()
            srv = server.return_value.__enter__.return_value
            self.assertFalse(srv.no_auth)
            self.assertEqual(srv.auth, b"Bearer " + b"x" * 24)
            self.assertEqual(runtime.call_args.kwargs["backend"], "nvfp4")
            runtime.return_value.load.assert_not_called()
            srv.serve_forever.assert_called_once()

    def test_preload_no_auth_before_serving(self):
        argv = [
            "glimmer.local_api",
            "--backend",
            "int4",
            "--device",
            "1",
            "--model",
            "dummy",
            "--assistant",
            "none",
            "--preload",
            "--no-auth",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.dict(os.environ, {}, clear=True),
            patch.object(api, "LocalServer") as server,
            patch.object(api, "TextTokenizer"),
            patch.object(sm, "Sm86Engine") as engine,
            patch.object(api, "SmartUnloadMonitor"),
        ):
            srv = server.return_value.__enter__.return_value

            def ready(**kwargs):
                self.assertIs(srv.runtime.engine, engine.return_value)
                self.assertGreater(srv.runtime.last, 0)
                self.assertTrue(srv.no_auth)

            srv.serve_forever.side_effect = ready
            api.main()
            self.assertEqual(server.call_args.args[0][0], "127.0.0.1")
            srv.serve_forever.assert_called_once()
            engine.assert_called_once()
            with patch.object(sys, "stderr"), self.assertRaises(SystemExit):
                argv.extend(["--idle", "-1"])
                api.main()

    def test_runtime_load_and_idle_unload(self):
        with (
            patch.object(api, "TextTokenizer"),
            patch.object(sm, "Sm86Engine") as engine,
            patch.object(sm86_warm.Sm86WarmSnapshot, "capture") as capture,
            patch.object(sm86_warm.Sm86HostPrefix, "archive_for_sleep") as archive,
            patch.object(api, "available_ram_mib", return_value=32768),
        ):
            rt = api.Runtime(
                262144,
                10,
                backend="int4",
                device=1,
                assistant="none",
                host_prefix=True,
                warm_sleep=True,
                block_kv=True,
            )
            rt.load()
            self.assertEqual(
                engine.call_args.args, (api.INT4_DEFAULT, 262144, None, True, None)
            )
            self.assertEqual(engine.call_args.kwargs["device"], 1)
            self.assertTrue(rt.host_prefix and rt.warm_sleep_enabled)
            self.assertFalse(rt.block_kv_cfg.enabled)
            self.assertIsInstance(rt._host_prefix, sm86_warm.Sm86HostPrefix)
            api.LocalServer.service_actions(SimpleNamespace(runtime=rt, dashboard=None))
            capture.assert_called_once_with(engine.return_value)
            archive.assert_called_once_with(engine.return_value)
            engine.return_value.g.close.assert_called_once()
            self.assertIsNone(rt.engine)
            self.assertEqual(rt.last_unload_reason, "idle_timeout")
            rt.load()
            self.assertIs(
                engine.call_args.kwargs["warm_snapshot"], capture.return_value
            )
            self.assertIs(rt.engine.host_prefix, rt._host_prefix)
            rt.unload(cold=False)
            self.assertEqual(archive.call_count, 2)
            self.assertIs(rt.warm_snapshot, capture.return_value)
            rt.unload(cold=True, reason="shutdown")
            capture.return_value.release.assert_called_once()

    @unittest.skipUnless(HAS_TORCH, "Requires torch tensors")
    def test_runtime_warm_wake_restores_host_kv(self):
        # Real snapshot traversal and KV transfers, with a tiny CPU target.
        target = Target()
        stage = target.stages[0]
        t = torch.ones(1)
        linear = SimpleNamespace(w=t, meta=t, mt=t, bits=16, n=1, k=1)
        stage.local_cap, stage.trig, stage.head = 4096, t, linear
        stage.embed = SimpleNamespace(q=t, z=t, s=t)
        stage.layers = [
            SimpleNamespace(
                i=0,
                window=0,
                cap=4096,
                k=torch.full((4096,), 7),
                v=torch.full((4096,), 9),
                pre=t,
                post=t,
                middle=t,
                end=t,
                next=t,
                qkvg=linear,
                out=linear,
                gu=linear,
                down=linear,
            )
        ]
        with (
            patch.object(api, "TextTokenizer"),
            patch.object(sm, "Glimmer", return_value=target) as cold,
            patch.object(sm, "local_capacity", return_value=4096, create=True),
            patch.object(sm.Sm86Engine, "free_memory", return_value=0),
            patch.object(torch.cuda, "device", return_value=nullcontext()),
            patch.object(torch.cuda, "empty_cache"),
            patch.object(torch.cuda, "is_available", return_value=False),
            patch.object(sm86_warm, "enough_warm_ram", return_value=True),
            patch.object(sm86_warm, "available_ram_mib", return_value=32768),
            patch.object(api, "available_ram_mib", return_value=32768),
        ):
            rt = api.Runtime(
                4096,
                0,
                backend="int4",
                device="cpu",
                model="dummy",
                assistant="none",
                warm_sleep=True,
                host_prefix_mib=1,
                number_grammar=False,
            )
            ids = [1] * 1024
            rt.load().generate(ids, 1, reuse=True)
            rt.sleep()
            self.assertIsInstance(rt.warm_snapshot, sm86_warm.Sm86WarmSnapshot)
            self.assertEqual(rt._host_prefix.budget, 1 << 20)
            self.assertIsNotNone(rt._host_prefix.saved)
            e = rt.load()
            cold.assert_called_once()
            self.assertIsNot(e.inner, target)
            e.inner.calls, e.inner.tokens = [], iter(())
            layer = e.inner.stages[0].layers[0]
            layer.k.zero_()
            layer.v.zero_()
            seen = []
            _, stats = e.generate(ids + [2], 1, reuse=True, on_prefix=seen.append)
            self.assertEqual((seen, stats["cached"]), ([1024], 1024))
            self.assertEqual(e.inner.calls[0][:2], ([2], 1024))
            self.assertEqual(stats["host_action"], "restore")
            self.assertEqual(stats["host_bytes"], 1024 * 2 * layer.k.element_size())
            self.assertGreaterEqual(stats["host_ms"], 0)
            self.assertTrue((layer.k[:1024] == 7).all() and (layer.v[:1024] == 9).all())
            e.clear_prefix()
            self.assertIsNone(rt._host_prefix.saved)
            rt.unload()

    def test_linux_auto_device_selection(self):
        torch = Mock()
        with (
            patch.dict(sys.modules, {"torch": torch}),
            patch.object(sys, "platform", "linux"),
            patch.dict(os.environ, {}, clear=True),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(torch.cuda, "get_device_capability", return_value=(8, 6)),
        ):
            self.assertEqual(api.resolve_backend("auto", None), ("int4", 1))
            self.assertEqual(os.environ["CUDA_DEVICE_ORDER"], "PCI_BUS_ID")
            with patch.object(torch.cuda, "device_count", return_value=1):
                self.assertEqual(api.resolve_backend("int4", None), ("int4", 0))
            with patch.object(
                torch.cuda, "get_device_capability", return_value=(12, 0)
            ):
                self.assertEqual(api.resolve_backend("auto", None), ("nvfp4", 0))
        with patch.object(sys, "platform", "win32"):
            self.assertEqual(api.resolve_backend("auto", None), ("nvfp4", 0))

    def test_int4_assistant_selectors_and_missing_ko(self):
        from glimmer import __main__ as cli

        with (
            TemporaryDirectory() as tmp,
            patch.object(api, "INT4_ASSISTANT", Path(tmp) / "INT4-assistant") as stock,
            patch.dict(os.environ, {"QALT_ASSISTANT": "ko"}),
            patch.object(api, "TextTokenizer"),
        ):
            ko = stock.with_name("INT4-assistant-KO-DFlash2")
            stock.mkdir()
            self.assertEqual(api.int4_assistant("stock"), stock)
            self.assertIsNone(api.int4_assistant("none"))
            self.assertEqual(api.int4_assistant("custom"), Path("custom"))
            for main, argv in [
                (api.main, ["glimmer.local_api", "--backend", "int4"]),
                (
                    cli.main,
                    [
                        "glimmer",
                        "--model",
                        "fake",
                        "--assistant",
                        "ko",
                        "--prompt",
                        "hi",
                    ],
                ),
            ]:
                with (
                    patch.object(sys, "argv", argv),
                    patch.dict(sys.modules, {"torch": None}),
                    patch.object(sys, "stderr", new_callable=io.StringIO) as err,
                    self.assertRaises(SystemExit),
                ):
                    main()
                self.assertIn(
                    "Run: python -m glimmer.apply_ko_dflash2 --format int4",
                    err.getvalue(),
                )
            ko.mkdir()
            self.assertEqual(api.int4_assistant("KO"), ko)
            self.assertEqual(
                api.Runtime(4096, 0, backend="int4", device=1).assistant, ko
            )
            os.environ["QALT_ASSISTANT"] = "none"
            self.assertIsNone(api.int4_assistant(None))

    def test_single_gpu_cli(self):
        from glimmer import __main__ as cli

        fake = Mock()
        tok = fake.AutoTokenizer.from_pretrained.return_value
        tok.encode.return_value = [1, 2]
        tok.decode.return_value = " to=user<|message|>OK<|eot|>"
        argv = [
            "glimmer",
            "--model",
            "fake",
            "--single-gpu",
            "--lead-gpu",
            "1",
            "--prompt",
            "hi",
        ]
        ctor = Mock()
        with (
            patch.dict(
                sys.modules,
                {"transformers": fake, "glimmer.engine": SimpleNamespace(Glimmer=ctor)},
            ),
            TemporaryDirectory() as tmp,
            patch.object(api, "INT4_ASSISTANT", Path(tmp) / "INT4-assistant") as stock,
            patch.dict(os.environ, {"QALT_ASSISTANT": "none"}),
            patch.object(sys, "argv", argv),
            patch("builtins.print"),
        ):
            ctor.return_value.generate.return_value = (
                [STOP[0]],
                {"prompt": 2, "pp": 1, "tg": 1, "total": 1},
            )
            cli.main()
            self.assertIsNone(ctor.call_args.kwargs["assistant"])
            for selector, path in [
                ("ko", stock.with_name("INT4-assistant-KO-DFlash2")),
                ("stock", stock),
            ]:
                path.mkdir()
                with patch.object(sys, "argv", argv + ["--assistant", selector]):
                    cli.main()
                self.assertEqual(ctor.call_args.kwargs["assistant"], path)
        self.assertEqual(ctor.call_args.kwargs["devices"], (1,))
        self.assertFalse(ctor.call_args.kwargs["parallel"])
        self.assertFalse(ctor.call_args.kwargs["pipeline"])


@unittest.skipIf(sys.platform == "win32", "Linux sensors")
class LinuxTests(unittest.TestCase):
    def test_service_cli_without_model_load(self):
        argv = [
            "glimmer.local_api",
            "--backend",
            "int4",
            "--device",
            "1",
            "--ctx",
            "12000",
            "--model",
            "dummy",
            "--model-id",
            "custom",
            "--assistant",
            "none",
            "--smart-unload",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.dict(os.environ, {"QALT_API_KEY": "x" * 32}),
            patch.object(api, "TextTokenizer") as tokenizer,
            patch.object(api, "LocalServer") as server,
            patch.object(api, "SmartUnloadMonitor") as monitor,
        ):
            api.main()
        rt = server.return_value.__enter__.return_value.runtime
        tokenizer.assert_called_once_with(Path("dummy"))
        self.assertEqual((rt.ctx, rt.device, rt.model_id), (12000, 1, "custom"))
        self.assertIsNone(rt.assistant)
        self.assertIsNone(rt.engine)
        cfg = monitor.call_args.args[0]
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.device_index, 1)

    def test_compute_probe_and_grace(self):
        cfg = smart_unload.SmartUnloadConfig(enabled=True, device_index=1)
        rows = f"{os.getpid()}, python, 12345\n13, /bin/sunshine, 511\n14, xdg-desktop-portal, 90\n"
        with patch.object(
            smart_unload.subprocess, "check_output", return_value=rows
        ) as smi:
            self.assertFalse(smart_unload.default_smart_unload_enabled())
            self.assertIsNone(smart_unload._linux_compute_app(cfg))
            self.assertEqual(
                smi.call_args.args[0],
                [
                    "nvidia-smi",
                    "--id=1",
                    "--query-compute-apps=pid,process_name,used_memory",
                    "--format=csv,noheader,nounits",
                ],
            )
            smi.return_value += "9000, /opt/ComfyUI/python, 88\n"
            monitor = smart_unload.SmartUnloadMonitor(cfg)
            monitor._stop.wait = lambda _: monitor._stop.set()
            monitor._run()
            self.assertEqual(
                monitor.evaluate(
                    loaded=True,
                    idle_seconds=2,
                    has_warm_snapshot=False,
                    warm_sleep_seconds=0,
                ),
                ("cold_unload", "cuda_compute:python"),
            )
            smi.side_effect = FileNotFoundError
            self.assertIsNone(smart_unload._linux_compute_app(cfg))
            cfg.enabled = False
            smi.reset_mock()
            self.assertIsNone(smart_unload._linux_compute_app(cfg))
            smi.assert_not_called()

    def test_dashboard_samples_and_tailnet(self):
        rt = SimpleNamespace(idle=300, ctx=262144, backend="int4", device=1)
        t = dashboard.GlimmerTelemetry(rt, api.INT4_MODEL, api.INT4_DEFAULT)
        with patch.object(dashboard.subprocess, "check_output") as smi:
            smi.return_value = "RTX 3090, 22, 7, 1000, 24000, 23000, 60, 123, N/A, 1500"
            stop = threading.Event()
            stop.wait = lambda _: stop.set()
            t.monitor(stop)
            self.assertIn("--id=1", smi.call_args.args[0])
            self.assertEqual(dashboard.free_vram_mib(1), 23000)
            snapshot = t.snapshot()
            self.assertEqual(snapshot["engine"]["quant"], "INT4")
            self.assertEqual(snapshot["gpu_phase"], {})
            self.assertEqual(snapshot["lanes"], [])
            self.assertEqual(snapshot["gpu"]["temp_c"], 60)
            self.assertEqual(snapshot["series"][-1]["gpu_util"], 22)
            smi.return_value = json.dumps(
                {
                    "Self": {"DNSName": "Node.Example.", "UserID": 1},
                    "User": {"1": {"LoginName": "owner"}},
                    "BackendState": "Running",
                }
            )
            self.assertEqual(dashboard.tailnet_identity(), ("node.example", "owner"))
            self.assertEqual(str(smi.call_args.args[0][0]), "/usr/bin/tailscale")
            smi.side_effect = FileNotFoundError
            self.assertEqual(dashboard.free_vram_mib(1), 0)


class HttpTests(unittest.TestCase):
    def setUp(self):
        with patch.object(api, "TextTokenizer"):
            self.rt = api.Runtime(
                262144,
                0,
                backend="int4",
                device=1,
                assistant="none",
                model_id="local-int4",
            )
        self.rt.tok.apply_chat_template.return_value = [1] * 80
        self.pieces = [" to=user<|message|>OK", "<|eot|>"]
        self.rt.tok.decode.side_effect = lambda ids: "".join(
            "<|eot|>" if i in STOP else self.pieces[i] for i in ids
        )
        self.engine = Mock(previous=())
        self.engine.generate.side_effect = self.generate
        self.rt.load = lambda: self.engine
        self.body = {
            "messages": [{"role": "user", "content": "hello"}],
            "model": "local-int4",
        }
        self.server = api.LocalServer(("127.0.0.1", 0), api.Handler)
        self.server.auth = b"Bearer test"
        self.server.runtime = self.rt
        worker = threading.Thread(
            target=self.server.serve_forever, args=(0.01,), daemon=True
        )
        worker.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(self.server.shutdown)

    def generate(self, ids, limit, **kw):
        out = []
        for token in [*range(len(self.pieces) - 1), STOP[0]]:
            out.append(token)
            kw["on_tokens"](out)
            if kw["stop_when"] and kw["stop_when"](out):
                break
        return out, {
            "cached": 5,
            "tg": 42,
            "pp": 100,
            "generated": len(out),
            "prompt": len(ids),
            "prefill_s": 0.75,
            "decode_s": 0.1,
            "ttft": 0.75,
            "draft_mode": kw.get("draft_mode", "auto"),
            "draft_pauses": 1,
            "draft_paused_steps": 8,
            "proposed": 15,
            "accepted": 1,
            "steps": 1,
        }

    def request(
        self,
        path="/v1/chat/completions",
        body=None,
        auth=True,
        status=200,
        headers=None,
    ):
        conn = HTTPConnection(*self.server.server_address, timeout=3)
        headers = {"Content-Type": "application/json", **(headers or {})}
        if auth:
            headers["Authorization"] = "Bearer test"
        try:
            conn.request(
                "GET" if body is None else "POST",
                path,
                None if body is None else json.dumps(body),
                headers,
            )
            response = conn.getresponse()
            data = response.read().decode()
            self.assertEqual(response.status, status, data)
            if response.getheader("Content-Type").startswith("text/event-stream"):
                self.assertIn("data: [DONE]", data)
                return [
                    json.loads(line[6:])
                    for line in data.splitlines()
                    if line.startswith("data: {")
                ]
            return json.loads(data)
        finally:
            conn.close()

    def test_image_url_data_payload(self):
        buf = io.BytesIO()
        Image.new("RGB", (56, 28), "red").save(buf, format="PNG")
        url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        content = [
            {"type": "image_url", "image_url": {"url": url}},
            {"type": "text", "text": "What color?"},
        ]
        self.rt.tok.apply_chat_template.return_value = "see <|patch|>"
        ids = [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 2]
        self.rt.tok.encode.return_value = ids
        reply = self.request(body={"messages": [{"role": "user", "content": content}]})
        self.assertEqual(reply["choices"][0]["message"]["content"], "OK")
        self.rt.tok.encode.assert_called_once_with(
            "see <|image_start|><|patch|><|patch|><|image_end|>"
        )
        self.assertEqual(self.engine.generate.call_args.args[0], ids)
        (image,) = self.engine.generate.call_args.kwargs["images"]
        self.assertEqual((image.grid_thw, image.num_tokens), ((1, 2, 4), 2))

    def test_health_auth_and_models(self):
        self.assertEqual(
            self.request("/health", auth=False),
            {
                "status": "ok",
                "service": "qalt-native",
                "loaded": False,
                "model": "local-int4",
                "backend": "int4",
                "device": 1,
                "max_context": 262144,
                "version": __version__,
            },
        )
        self.rt.engine = self.engine
        self.assertTrue(self.request("/health", auth=False)["loaded"])
        self.request("/v1/models", auth=False, status=401)
        model = self.request("/v1/models")["data"][0]
        self.assertEqual(model["engine_version"], __version__)
        self.assertEqual((model["id"], model["kv_cache_dtype"]), ("local-int4", "fp16"))
        self.request(body={**self.body, "model": api.MODEL}, status=400)
        self.rt.backend, self.rt.model_id = "nvfp4", api.MODEL
        self.assertEqual(
            self.request("/v1/models")["data"][0]["kv_cache_dtype"], "int8"
        )
        self.request(body={**self.body, "model": "muse-glimmer-1.5-30b"}, status=400)
        self.engine.generate.assert_not_called()

    def test_no_auth_only_on_loopback(self):
        self.server.no_auth = True
        self.request("/v1/models", auth=False)
        self.request(body=self.body, auth=False)
        self.request(
            "/v1/models",
            auth=False,
            headers={"Origin": "https://example.org"},
            status=401,
        )
        handler = Mock(server=self.server, headers={}, client_address=("192.0.2.1", 10))
        self.assertFalse(api.Handler.authorized(handler))
        self.assertEqual(handler.reply.call_args.args[0], 401)

    def test_reasoning_header_and_body_precedence(self):
        self.pieces[0] = " to=self<|message|>steps<|eom|> to=user<|message|>OK"
        tools = [{"type": "function", "function": {"name": "lookup"}}]
        body = {**self.body, "tools": tools}
        header = {"X-QALT-Include-Reasoning": "1"}
        for req, headers, expected in [
            (self.body, {}, True),
            (body, {}, False),
            (body, header, True),
            (body, {"X-QALT-Include-Reasoning": "0"}, False),
            ({**body, "include_reasoning": True}, {}, True),
            ({**self.body, "include_reasoning": False}, header, False),
        ]:
            msg = self.request(body=req, headers=headers)["choices"][0]["message"]
            self.assertEqual(
                msg.get("reasoning_content"), "steps" if expected else None
            )
        chunks = self.request(
            body={**body, "stream": True}, headers={"X-QALT-Include-Reasoning": "true"}
        )
        self.assertEqual(
            "".join(
                c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks
            ),
            "steps",
        )

    def test_peer_vram(self):
        body = {"peer": True, "reserve_mib": 12000}
        with patch.object(
            api.subprocess, "check_output", return_value="1, 500\n0, 20000\n"
        ) as smi:
            self.server.no_auth = True
            result = self.request("/v1/vram", body, auth=False)
            self.assertEqual(result, {"ok": True, "lent": 0, "vram_free_mib": 20000})
            self.assertEqual(
                smi.call_args.args[0],
                [
                    "nvidia-smi",
                    "--query-gpu=index,memory.free",
                    "--format=csv,noheader,nounits",
                ],
            )
            self.assertEqual(smi.call_args.kwargs["timeout"], 1.0)
            self.rt.device = 0
            result = self.request("/v1/vram", {"peer": True, "reserve_mib": None})
            self.assertEqual(result["vram_free_mib"], 500)
            smi.return_value = "0, 1000\n1, N/A"
            self.request("/v1/vram", body, status=503)
            smi.side_effect = FileNotFoundError
            self.request("/v1/vram", body, status=503)
            for invalid in ({}, {"peer": False}, {**body, "reserve_mib": True}):
                self.request("/v1/vram", invalid, status=400)
            self.rt.backend = "nvfp4"
            self.request("/v1/vram", body, status=404)
        self.engine.generate.assert_not_called()

    def test_metrics_hardware_and_history(self):
        with (
            patch.object(
                Path,
                "read_text",
                return_value="MemTotal: 8192 kB\nMemAvailable: 3072 kB",
            ),
            patch.object(
                api.subprocess, "check_output", return_value="23, 54, 500, 24576\n"
            ) as smi,
        ):
            data = self.request("/metrics", auth=False)
            self.assertEqual(
                data["engine"],
                {"model": "local-int4", "version": __version__, "backend": "int4"},
            )
            self.assertEqual(
                data["hardware"],
                {
                    "cpu": 0.0,
                    "ram_used": 5,
                    "ram_total": 8,
                    "gpus": [
                        {"util": 23, "temp": 54, "mem_used": 500, "mem_total": 24576}
                    ],
                },
            )
            self.assertEqual(smi.call_args.kwargs["timeout"], 1.0)
            self.assertEqual(data["live"]["state"], "unloaded")
            self.assertEqual(data["requests"], [])
        self.rt.engine = self.engine
        self.request(body={**self.body, "messages": []}, status=400)
        self.request(body={**self.body, "stream": True})
        with (
            patch.object(Path, "read_text", side_effect=FileNotFoundError),
            patch.object(
                api.subprocess,
                "check_output",
                side_effect=api.subprocess.TimeoutExpired("smi", 1),
            ),
        ):
            data = self.request("/metrics", auth=False)
        self.assertEqual(
            data["hardware"], {"cpu": 0.0, "ram_used": 0, "ram_total": 0, "gpus": []}
        )
        self.assertEqual(
            data["live"],
            {
                "state": "idle",
                "queued": 0,
                "tok_s": 0.0,
                "tok_s_mean": 42,
                "prefill_tok_s_mean": 100,
            },
        )
        (row,) = data["requests"]
        self.assertGreater(row["time"], 0)
        self.assertGreaterEqual(row["duration_s"], 0)
        self.assertEqual(
            (row["finish"], row["prompt_tokens"], row["reused"]), ("stop", 80, 5)
        )
        self.assertEqual((row["prompt_ms"], row["decode_tok_s"]), (750, 42))
        for i in range(33):
            self.rt.begin()
            self.rt.record(i, {"tg": i, "cached": 0}, "length")
        self.assertEqual(
            [r["prompt_tokens"] for r in self.rt.requests], list(range(32, 0, -1))
        )

    def test_sampler_overflow_returns_400_and_probes_do_not_bias_metrics(self):
        for key in ("temperature", "top_p", "repetition_penalty"):
            bad = self.request(body={**self.body, key: 10**400}, status=400)
            self.assertEqual(bad["error"]["code"], "invalid_request")
        self.request(body=self.body, headers={"X-QALT-Client": "soak"})
        self.assertFalse(self.rt.requests)
        self.request(body=self.body)
        self.assertEqual(len(self.rt.requests), 1)

    def test_live_metrics_during_serial_generation(self):
        self.rt.engine = self.engine
        reading, generating = threading.Event(), threading.Event()
        decode, finish = threading.Event(), threading.Event()
        owners = []

        def generate(ids, limit, **kwargs):
            owners.append(threading.get_ident())
            reading.set()
            decode.wait(3)
            kwargs["on_tokens"]([0])
            kwargs["on_tokens"]([0, STOP[0]])
            generating.set()
            finish.wait(3)
            return [0, STOP[0]], {"tg": 2, "cached": 0}

        self.engine.generate.side_effect = generate
        with (
            patch.object(api, "hardware_metrics", return_value={}),
            ThreadPoolExecutor(2) as pool,
        ):
            first = pool.submit(self.request, body=self.body)
            try:
                self.assertTrue(reading.wait(2))
                self.assertEqual(
                    self.request("/metrics", auth=False)["live"]["state"], "reading"
                )
                second = pool.submit(self.request, body=self.body)
                decode.set()
                self.assertTrue(generating.wait(2))
                deadline = time.monotonic() + 1
                while True:
                    live = self.request("/metrics", auth=False)["live"]
                    if live["queued"] or time.monotonic() >= deadline:
                        break
                    time.sleep(0.01)
                self.assertEqual((live["state"], live["queued"]), ("generating", 1))
                self.assertGreater(live["tok_s"], 0)
                self.assertEqual(len(owners), 1)
            finally:
                decode.set()
                finish.set()
            first.result()
            second.result()
            self.assertEqual(owners[0], owners[1])

    def test_sync_settings_seed_and_limits(self):
        reply = self.request(
            body={
                **self.body,
                "seed": 53,
                "max_tokens": 131072,
                "model": "muse-glimmer-1.5-30b",
            }
        )
        self.assertEqual(reply["model"], "local-int4")
        self.assertEqual(reply["choices"][0]["message"]["content"], "OK")
        self.assertEqual(
            reply["effective_settings"],
            {"reasoning_effort": "xhigh", "draft_mode": "auto"},
        )
        self.assertEqual(reply["timings"]["prompt_n"], 75)
        self.assertEqual(reply["timings"]["predicted_per_second"], 42)
        self.assertEqual(reply["usage"]["prompt_tokens_details"]["cached_tokens"], 5)
        args, kw = self.engine.generate.call_args
        self.assertEqual(args[1], 131072)
        s = kw["sampling"]
        self.assertEqual(
            (s.temperature, s.top_p, s.top_k, s.gpu_seed),
            (0.5, 0.95, 64, Sampler(seed=53).gpu_seed),
        )
        self.request(body={**self.body, "max_tokens": 131073}, status=400)
        self.request(body={**self.body, "temperature": 0})
        self.assertNotIn("sampling", self.engine.generate.call_args.kwargs)

    def test_stream_and_sync_stop(self):
        self.pieces = [" to=user<|message|>hello EN", "D secret", "<|eot|>"]
        req = {**self.body, "stop": "END", "draft_mode": "off"}
        self.assertEqual(
            self.request(body=req)["choices"][0]["message"]["content"], "hello "
        )
        chunks = self.request(
            body={**req, "stream": True, "stream_options": {"include_usage": True}}
        )
        content = "".join(
            c["delta"].get("content", "") for r in chunks for c in r["choices"]
        )
        self.assertEqual(content, "hello ")
        self.assertEqual(chunks[-2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[-1]["effective_settings"]["draft_mode"], "off")
        self.assertEqual(chunks[-1]["timings"]["draft_paused_steps"], 8)
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], 2)
        self.assertEqual(self.engine._clear_active.call_count, 2)

    def test_tools(self):
        self.pieces[0] = (
            ' to=lookup<|message|><atem:function_calls><atem:invoke name="lookup">'
            '<atem:parameter name="n">7</atem:parameter></atem:invoke></atem:function_calls>'
        )
        fn = {
            "name": "lookup",
            "parameters": {"properties": {"n": {"type": "integer"}}},
        }
        reply = self.request(
            body={**self.body, "tools": [{"type": "function", "function": fn}]}
        )
        choice = reply["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertEqual(self.rt.requests[0]["finish"], "tool_calls")
        call = choice["message"]["tool_calls"][0]["function"]
        self.assertEqual(json.loads(call["arguments"]), {"n": 7})
        kw = self.engine.generate.call_args.kwargs
        self.assertTrue(kw["tools"])
        s = kw["sampling"]
        self.assertEqual((s.temperature, s.repetition_penalty), (0.6, 1.05))

    def test_hermes_compression(self):
        template = "Target ~10000 tokens. Be CONCRETE"
        messages = [{"role": role, "content": template} for role in ("system", "user")]
        self.request(
            body={
                **self.body,
                "messages": messages,
                "max_tokens": 8192,
                "qalt_task": "compression",
            }
        )
        sent = self.rt.tok.apply_chat_template.call_args.args[0]
        self.assertEqual(sent[0]["content"], "Target ~4096 tokens. Be CONCRETE")
        self.assertEqual(sent[1]["content"], template)
