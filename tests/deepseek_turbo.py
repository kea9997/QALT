"""CPU checks for DeepSeek Turbo, suffix drafting and nucleus sampling."""
import contextlib
import io
import json
import time
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
import server
from qwen_spec import AdaptiveLookup, SeriesDraft, Speculator, distribution, draw_logits
from repetition import run
from deepseek_bench import checks, throughput, read_chat


def policies():
    original = dict(spec_min_p=.85, prompt_lookup=True, mtp_max=1)
    cfg = server.draft_options(original, "exact", False)
    assert cfg == dict(original, spec_min_p=.98, adaptive_lookup=True, series_draft=True,
                       adaptive_verify=True)
    assert original == dict(spec_min_p=.85, prompt_lookup=True, mtp_max=1)
    strict = server.draft_options(dict(spec_min_p=.995, prompt_lookup=False), "exact", False)
    assert strict["spec_min_p"] == .995 and not strict["series_draft"]
    assert server.draft_options(original, "exact", True) is original
    assert server.draft_options(original, "fast", False) is original
    assert server.draft_options(original, "turbo", False)["spec_min_p"] == .85
    adaptive = server.draft_options(original, "adaptive", False)
    assert adaptive["adaptive_lookup"] and adaptive["spec_min_p"] == .85
    assert server.draft_options(dict(spec_min_p=.99), "adaptive", False)["spec_min_p"] == .99
    cfg = server.qalt_config.load(root / "qalt.example.json")
    ds = next(k for k, v in cfg["models"].items() if v["arch"] == "deepseek41")
    qwen = next(k for k, v in cfg["models"].items() if v["arch"] == "qwen_moe")
    with patch.object(server.text, "cublas_dir", return_value=root):
        a, env = server.options(["--model", ds, "--preset", "turbo"], cfg)
        dynamic, dyn_env = server.options(["--model", ds, "--preset", "adaptive"], cfg)
        assert not dynamic.tc_prefill and not dynamic.turbo_thinking_limit
        assert not any(k in dyn_env for k in ("TC_DYN_K", "TC_PREFILL_RAM_CAP", "TC_TENSOR_PREFILL"))
        assert server.policy_options(dynamic, dict(preset="turbo", prefill_mode="auto"),
                                     dict(preset="adaptive"))["prefill_mode"] == "full"
        server.select_model(dynamic, qwen)
        assert dynamic.preset != "adaptive"
        server.select_model(dynamic, ds)
        assert dynamic.preset == "adaptive"
        for flags in (["--model", qwen], ["--model", ds, "--turbo-thinking-limit", "128"],
                      ["--model", ds, "--prefill-vram-only"], ["--model", ds, "--tc-prefill"]):
            with contextlib.redirect_stderr(io.StringIO()), np.testing.assert_raises(SystemExit):
                server.options(["--preset", "adaptive", *flags], cfg)
        assert a.tc_prefill and a.turbo_auto
        assert a.turbo_thinking_limit == 0
        limited, _ = server.options(["--model", ds, "--preset", "turbo", "--turbo-thinking-limit", "512"], cfg)
        assert limited.turbo_thinking_limit == 512
        assert server.effective_prefill("auto", 128) == "full"
        assert server.effective_prefill("auto", 129) == "zero-ssd"
        assert server.effective_prefill("auto", 512) == "zero-ssd"
        assert server.effective_prefill("auto", 513) == "vram-only"
        for mode in server.BUDGETS:
            assert server.effective_prefill(mode, 250) == mode
        manual, _ = server.options(["--model", ds, "--preset", "turbo", "--prefill-vram-only"], cfg)
        assert not manual.turbo_auto and manual.prefill_vram_only
        assert tuple(float(env[k]) for k in ("TC_DYN_K", "TC_DYN_TAU", "TC_DYN_RAM_TAU",
                                              "TC_DYN_MAX_MISS")) == server.TURBO_ROUTE
        cur = dict(preset="fast", prefill_mode="vram-only")
        auto = server.policy_options(a, cur, dict(preset="turbo"))
        assert auto == dict(preset="turbo", prefill_mode="auto")
        assert server.policy_options(a, auto, dict(preset="fast")) == cur
        with np.testing.assert_raises(ValueError):
            server.policy_options(a, cur, dict(prefill_mode="auto"))
        assert server.policy_options(a, cur, dict(preset="exact"))["prefill_mode"] == "full"
        server.select_model(a, qwen)
        assert a.preset != "turbo"
        with np.testing.assert_raises_regex(ValueError, "DeepSeek"):
            server.policy_options(a, cur, dict(preset="turbo"))
        server.select_model(a, ds)
        assert a.preset == "turbo"
        with contextlib.redirect_stderr(io.StringIO()), np.testing.assert_raises(SystemExit):
            server.options(["--model", qwen, "--preset", "turbo"], cfg)


def auto_prefill():
    for cached, fresh in ((0, 128), (0, 129), (500, 128), (500, 129)):
        engine = Mock(mode="auto", logits=np.zeros(32, dtype=np.float32))
        engine.lib.decoder_prepare_prefix.return_value = cached
        engine.lib.decoder_prefill.return_value = 0
        engine.args.auto_snapshot = False
        engine.args.layer_prefill = True
        events = []
        engine._native_policy.side_effect = lambda p, n: events.append((p, n))
        def evaluate(*args):
            events.append("prefill")
            return 0
        engine.lib.decoder_prefill.side_effect = evaluate
        ids = [0] * (cached + fresh)
        assert server.Engine.prefill(engine, ids, lambda: None, manual=True) == cached
        assert events == [("balanced" if fresh <= 128 else "turbo", fresh), "prefill"]
    engine.kv.full_hit = True
    engine._native_policy.reset_mock()
    assert server.Engine.prefill(engine, ids, lambda: None) == len(ids)
    engine._native_policy.assert_not_called()


def suffixes():
    ids = list(range(16)) + list(range(6))
    lookup = AdaptiveLookup(ids)
    assert lookup.propose(0) == []
    assert lookup.propose(7) == [6, 7, 8]
    lookup.observe(3, 3)
    assert lookup.propose(7) == [6, 7, 8, 9, 10]
    lookup.observe(5, 5)
    assert lookup.propose(7) == list(range(6, 13))
    assert lookup.propose(1) == [6]
    lookup.observe(0, 1)
    assert not lookup.propose(7)
    assert AdaptiveLookup(ids).propose(7) == [6, 7, 8]
    assert not AdaptiveLookup(ids, window=8).propose(7)
    assert run("turbo", 16, 512, margin=1, speculative=True) == ("stop", list(range(16))*3 + [16])
    assert run("turbo", 16, 8) == ("length", list(range(8)))


def exact_budget():
    engine = Mock(logits=np.zeros(32))
    engine.lib.qalt_draft_status.return_value = 2
    engine.lib.qalt_accept.return_value = 0
    engine.lib.qalt_draft.return_value = 2
    def verify(ptr, inputs, n, logits, choices):
        for i in range(n):
            choices[i] = 2
        return 0
    engine.lib.qalt_verify.side_effect = verify
    cfg = server.draft_options(dict(mtp_max=1, prompt_lookup=False), "exact", False)
    spec = Speculator(engine, [], cfg)
    for _ in range(11):
        out = spec.batch(2, 8)
        assert out == [2]
        spec.commit(out)
    assert spec.mtp_calls == 8 and spec.steps == 11
    def confident(ptr, token, depth, logits, confidence):
        confidence._obj.value = .999
        return 2
    engine.lib.qalt_draft.side_effect = confident
    for _ in range(2):
        out = spec.batch(2, 8)
        assert out == [2, 2]
        spec.commit(out)
    assert spec.mtp_calls == 10 and spec.accepted == 2
    cfg["prompt_lookup"] = True
    lookup = Speculator(engine, [1,2,3,4,5,1,2,3], cfg).lookup
    for _ in range(2):
        assert lookup.propose(7) == [4]
        lookup.observe(1, 1)
    assert lookup.propose(7) == [4,5]
    lookup.observe(0, 2)
    assert not lookup.propose(7)


def series():
    class Bytes:
        def raw(self, t):
            return bytes([t])

        def encode(self, text):
            return list(text.encode())

    def predict(data, cap=7):
        draft = SeriesDraft(Bytes())
        for t in data[:-1]:
            draft.append(t)
        return bytes(draft.propose(data[-1], cap))

    assert predict(b"10|13|16|19|22|") == b"25|28|3"
    assert predict(b"10|13|16|19|22|2", 2) == b"5|"
    assert predict(b"10|13|16|19|22|9") == b""
    assert predict(b"10|13|16|19|22|", 0) == b""
    assert predict(b"1, 4, 9, 16, 26, ") == b""
    assert predict(b"9, 9, 9, 9, 9, ") == b""
    assert predict(b"1,5\n2,8\n3,13\n4,20\n5,29\n") == b"6,40\n7,"
    assert predict(b"9;8;7;6;5;") == b"4;3;2;1"
    assert predict(b"00,01,02,03,04,") == b""
    assert predict(b"1,2,3,4,5;") == b""

    # Reject the first predicted field and verify that only the target's
    # correction is emitted. A partial commit must not seed rejected rows.
    engine = Mock(logits=np.zeros(256))
    engine.chat.bpe = Bytes()
    engine.lib.qalt_draft_status.return_value = 0
    engine.lib.qalt_accept.return_value = 0
    def verify(ptr, inputs, n, logits, choices):
        assert n == 8 and bytes(list(inputs)[1:]) == b"6,7,8,9"
        choices[0] = ord("X")
        return 0
    engine.lib.qalt_verify.side_effect = verify
    cfg = dict(series_draft=True, prompt_lookup=True, adaptive_lookup=True)
    spec = Speculator(engine, [], cfg)
    for t in b"1,2,3,4,5":
        spec.series.append(t)
    out = spec.batch(ord(","), 8)
    assert out == [ord("X")]
    spec.commit(out)
    engine.lib.qalt_accept.assert_called_once_with(engine.ptr, 1)
    assert spec.accepted == 0 and spec.series.tail == b"1,2,3,4,5,"
    spec.observe_scalar(out[0])
    assert spec.lookup.history[-1] == ord("X") and spec.series.tail.endswith(b",X")
    # Point-mass proposals at nonzero temperature must be checked against
    # target draws. The first accepted draft is followed by a correction.
    def verify_sampling(ptr, inputs, n, logits, choices):
        assert n == 8 and logits == sampled.logits.ctypes.data
        sampled.logits.fill(-np.inf)
        sampled.logits[:, ord("X")] = 0
        sampled.logits[0, ord("X")] = -np.inf
        sampled.logits[0, ord("6")] = 0
        return 0
    engine.lib.qalt_verify.side_effect = verify_sampling
    sampled = Speculator(engine, [], cfg, temp=.6, top_p=.95)
    for t in b"1,2,3,4,5":
        sampled.series.append(t)
    result = sampled.batch(ord(","), 8)
    assert bytes(result) == b"6X"
    sampled.commit(result)
    assert sampled.accepted == 1 and sampled.series.tail.endswith(b"5,6")
    assert Speculator(engine, [], {}).series is None


def prose():
    words = "이 질문에 답하는 데 필요한 내용을 한 문장으로 간단히 정리해 보면 이런 의미가 됩니다".split()
    assert len(words) == 14
    raw = [(" " + word).encode() for word in words] + [b" next", b",", b" word"]
    tail = list(range(14))
    assert server.repeated_phrase(tail + [14, 15] + tail, raw.__getitem__) == 14
    assert server.repeated_phrase(tail + [15, 14] + tail, raw.__getitem__) is None
    raw[15] = b"."
    assert server.repeated_phrase(tail + [14, 15] + tail, raw.__getitem__) is None
    assert server.repeated_phrase([16]*40, raw.__getitem__) is None
    raw[15] = b","
    raw[4] = b"1:"
    assert server.repeated_phrase(tail + [14, 15] + tail, raw.__getitem__) is None
    for clause, expected in ((" 새로 지은 건물", 0), (" a b 1", None),
                             (" one one one", None), (" let x = y", None)):
        pieces = [(" " + word).encode() for word in clause.split()] + [b","]
        ids = list(range(len(pieces)))
        assert server.repeated_phrase(ids, pieces.__getitem__) is None
        assert server.repeated_phrase(ids * 2, pieces.__getitem__) == expected
    # A token boundary can fall inside a Hangul syllable.
    parts = [b" " + "오늘".encode()[:2], "오늘".encode()[2:], " 내일".encode(), " 모레".encode(), b","]
    assert server.repeated_phrase(list(range(5))*2, parts.__getitem__) == 0


def chat_stream():
    frames = [
        dict(choices=[dict(delta=dict(reasoning_content="draft"))]),
        dict(choices=[dict(delta=dict(content="답"))]),
        dict(choices=[dict(delta=dict(content="변"))]),
        dict(choices=[dict(delta={}, finish_reason="stop")]),
        dict(choices=[], usage=dict(completion_tokens=4), metrics=dict(decode_tok_s=27.3), thinking_limited=True),
    ]
    data = [b"data: " + json.dumps(frame).encode() for frame in frames] + [b"data: [DONE]"]
    message, row = read_chat(data, time.monotonic()-1)
    assert row["answer"] == "답변" and row["n"] == 4 and row["finish"] == "stop"
    assert 1 <= row["content_s"] <= row["wall_s"] and row["decode_tok_s"] == 27.3
    assert "draft" not in str(row) and message["reasoning_content"] == "draft"
    assert row["thinking_limited"] is True
    with np.testing.assert_raises_regex(RuntimeError, "incomplete"):
        read_chat(data[:-1], time.monotonic())
    assert checks("follow", "[(1, 9), (12, 12)]")["correct"]
    assert not checks("follow", "[(1, 9)]")["correct"]
    assert checks("merge", "def merge_ranges(items): return []")["defined"]
    assert not checks("merge", "def merge_ranges(")["parseable"]
    partial = "```python\nclass Cache: pass\n```\n```python\ndef test_cache():"
    assert not checks("code", partial, "length")["parseable"]
    full = partial + " pass\n```"
    assert checks("code", full, "stop")["test_count"] == 1
    assert not checks("code", full, "length")["stopped_with_parsed_code"]


def sampling():
    rng = np.random.default_rng(28)
    for logits in (rng.normal(size=129280).astype("f"), rng.normal(size=32768).astype("f") * 6,
                   np.zeros(129280, "f"), rng.integers(-16, 16, 4096).astype("f")):
        for t, p in ((.1, .9), (.6, .95), (1., .001), (1., .999999), (2., 1.)):
            scores = logits.astype(np.float64)
            ref = np.exp((scores - scores.max()) / t)
            ref /= ref.sum()
            if p < 1:
                order = np.argsort(-ref)
                ref[order[np.cumsum(ref[order]) - ref[order] >= p]] = 0
                ref /= ref.sum()
            np.testing.assert_array_equal(distribution(logits, t, p), ref)
            np.random.seed(30)
            dense = np.random.choice(len(ref), p=ref)
            np.random.seed(30)
            assert draw_logits(logits, t, p) == dense


if __name__ == "__main__":
    policies()
    auto_prefill()
    suffixes()
    series()
    exact_budget()
    prose()
    chat_stream()
    sampling()
    assert checks("math", "The answer is 3,367.")["contains_sum"]
    assert not checks("math", "The answer is 13367.")["contains_sum"]
    assert checks("numbers", "Example 1: 1, 2: 4...\n1: 1, 2: 4")["squares"]
    assert not checks("numbers", "1: 1, 2: 4")["complete"]
    assert not checks("numbers", "1: 1, 2: 9")["squares"]
    assert checks("numbers", "1: 1, 2: 9", "length")["pairs"] == 1
    assert checks("trace", "[13,12,11,10,9,8,7,17,-4,21,1,0]")["correct"]
    assert checks("logic", "No implication.\nNO")["correct"]
    assert checks("initials", '["ㅁ","ㄴ","ㄱ","ㅅ","ㅇ"]')["correct"]
    assert not checks("initials", '["ㄱ","ㄴ","ㄷ","ㅁ","ㅇ"]')["correct"]
    assert not checks("initials", '[{},1]')["correct"]
    assert not checks("eviction", '["C"]')["correct"]
    assert checks("eviction", '["A","C"]')["correct"]
    assert not checks("trace2", '[9,8,7,6,5,4,12,11,false]')["correct"]
    assert not checks("price", '"9300"')["correct"]
    assert not checks("logic", "YES")["correct"]
    assert not checks("sort", "[]")["correct"]
    assert throughput([dict(n=11, decode_tok_s=10), dict(n=21, decode_tok_s=20)]) == 15
    assert not checks("code", "_placeholder_here")["has_class_and_lock"]
    print("PASS Turbo policies, model switch, drafting, loop guard, streaming chat and nucleus parity")
