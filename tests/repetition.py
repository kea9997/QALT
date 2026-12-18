"""CPU checks for chat sampling, runaway stops and speculative KV commits."""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import server


def run(preset, period, limit, *, margin=10, temp=0, rp=1., speculative=False, think_limit=0,
        natural=False, switch_at=None, reasoning=False, marker_id=60):
    # A deterministic decoder which prefers the cyclic continuation over EOS.
    eos = period
    logits = np.zeros(period + 1, dtype=np.float32)
    emitted = []

    def predict(token):
        logits.fill(-100)
        logits[eos] = 10
        logits[(token + 1) % period] = 10 + margin

    predict(-1)
    engine = Mock(args=NS(preset=preset, tc_prefill=True), mode="vram-only", logits=logits, generic=False, gguf=False,
                  spec_cfg={"prompt_lookup": True} if speculative else None)
    engine.chat = NS(generic=False, eos=eos, bpe=NS(raw=lambda t: b"x"))
    engine.stats.return_value = [0] * 7
    engine.telemetry.lock = threading.Lock()
    engine.telemetry.engine = {}
    engine.kv.origin = "test"
    engine.kv.restore_ms = 0
    engine.prefill.return_value = 0
    engine.predict.side_effect = predict
    engine.lib.decoder_finish_turn.side_effect = lambda _: 1 + engine.telemetry.token.call_count
    transitions = []
    engine._native_policy.side_effect = lambda p: transitions.append((p, engine.telemetry.token.call_count))
    engine.check.side_effect = server.Engine.check.__get__(engine)
    engine.kv.active.commit.side_effect = lambda ids, *_: emitted.append(ids[1:])
    out = Mock(done=False, calls=[], block=None, thinking=reasoning)
    if think_limit:
        engine.chat.encode = lambda marker: [marker_id]
        engine.chat.bpe.raw = lambda t: b"</think>" if t == marker_id else b"x"
        out = server.Output(True, set(), [], lambda delta: None)
    with patch("qwen_spec.Speculator") as factory, patch("builtins.print"):
        spec = factory.return_value
        spec.batch.side_effect = lambda t, n: [(t+i+1) % period for i in range(min(n, 7))]
        spec.metrics.return_value = {}
        finish, usage, metrics = server.Engine.generate(
            engine, [0], out, limit, temp, 1, lambda: None, "test", repetition_penalty=rp, think_limit=think_limit)
        if think_limit and preset == "adaptive":
            assert "thinking_limited" not in metrics
            assert out.thinking != natural
            assert emitted[0].count(marker_id) == int(natural)
        elif think_limit and preset == "exact":
            assert "thinking_limited" not in metrics and out.thinking
            assert 60 not in emitted[0]
        elif think_limit:
            assert metrics["thinking_limited"] == (not natural) and not out.thinking
            assert len("".join(out.parts["reasoning_content"])) == emitted[0].index(60)
            assert "".join(out.parts["content"]) and emitted[0].count(60) == 1
        if speculative:
            committed = sum(len(c.args[0]) for c in spec.commit.call_args_list)
            assert committed + engine.predict.call_count == len(emitted[0]) - 1
            if preset == "turbo":
                assert spec.observe_scalar.call_args_list == engine.predict.call_args_list
                if usage["completion_tokens"] == limit and not think_limit:
                    assert engine.predict.call_count == 1
                    assert spec.batch.call_args_list[-1].args[0] > 24
            elif preset == "adaptive":
                assert committed == len(emitted[0]) - 1
            elif preset == "exact" and reasoning:
                assert committed == limit - 1
            else:
                assert committed == 3*period-1
    assert usage["completion_tokens"] == len(emitted[0])
    if preset == "adaptive":
        assert transitions == switch_at, transitions
    elif preset == "turbo":
        if switch_at is not None:
            assert transitions == switch_at, transitions
        else:
            assert [p for p, _ in transitions] == ["balanced", "turbo"]
    else:
        engine._native_policy.assert_not_called()
    return finish, emitted[0]


if __name__ == "__main__":
    # Unrestricted thought, including repeats, until a real end marker.
    # A switch may only happen after all consumed draft rows are committed.
    run("adaptive", 16, 95, speculative=True, think_limit=20,
        switch_at=[("exact", 0), ("exact", 95)])
    run("adaptive", 30, 126, speculative=True, think_limit=20,
        switch_at=[("exact", 0), ("turbo", 64), ("exact", 92), ("exact", 126)])
    run("adaptive", 160, 132, speculative=True, think_limit=20, natural=True,
        switch_at=[("exact", 0), ("turbo", 110), ("exact", 132)])
    run("adaptive", 160, 80, speculative=True,
        switch_at=[("exact", 0), ("turbo", 8), ("exact", 80)])
    run("adaptive", 200, 160, speculative=True, think_limit=20, natural=True, marker_id=94,
        switch_at=[("exact", 0), ("turbo", 64), ("exact", 95), ("turbo", 144), ("exact", 160)])
    for value in (True, None, "1.5", .49, 2.01, float("nan")):
        try:
            server.DecoderSession.complete(None, Mock(), {"repetition_penalty": value}, "api")
        except ValueError as exc:
            assert "repetition_penalty" in str(exc)
        else:
            raise AssertionError(value)
    cycle = list(range(16))
    assert server.loop_guard(cycle*3, False) == (0, False)
    assert server.loop_guard(cycle*3+[99], False) == (None, False)
    assert server.loop_guard(cycle*4, True) == (None, False)
    scores = np.array([-2., 4., 3.], dtype=np.float32)
    assert server.adjust_logits(scores, [0, 1], 1., None) is scores
    for rp in (.5, 2.):
        adjusted = server.adjust_logits(scores, [0, 1, 1], rp, None)
        np.testing.assert_array_equal(adjusted, [-2*rp, 4/rp, 3])
        np.testing.assert_array_equal(scores, [-2, 4, 3])
    for p in (8, 16, 64):
        cycle = list(range(p))
        assert run("fast", p, 512, margin=1, speculative=True) == ("stop", cycle*3+[p])
        assert run("balanced", p, 512) == ("stop", cycle*5)
        assert run("exact", p, 4*p, margin=1) == ("length", cycle*4)
        if p >= 16:
            assert run("exact", p, 512) == ("stop", cycle*5)
    assert run("fast", 1, 100, margin=1) == ("stop", [0]*16+[1])
    assert run("balanced", 1, 100) == ("stop", [0]*32)
    assert run("exact", 1, 32) == ("length", [0]*32)
    assert run("exact", 16, 96, reasoning=True) == ("length", list(range(16))*6)
    assert run("exact", 1, 64, temp=.6, reasoning=True) == ("length", [0]*64)
    assert run("exact", 1, 96, think_limit=24, reasoning=True) == ("length", [0]*96)
    assert run("exact", 1, 96, speculative=True, think_limit=24, reasoning=True) == ("length", [0]*96)
    assert run("fast", 8, 50, margin=9, rp=2.) == ("stop", list(range(8))+[8])
    # Interrupt the second speculative window. Discard its unused tail,
    # apply the one-step penalty and resume verification after it clears.
    with patch.object(server, "loop_guard", side_effect=lambda ids, _: (11 if len(ids)==11 else None, False)):
        assert run("turbo", 64, 36, speculative=True) == ("length", list(range(36)))
    # The verifier must not draft past the reserved answer budget.
    for spec in (True, False):
        _, generated = run("turbo", 64, 12, speculative=spec, think_limit=5)
        assert generated.index(60) == 5 and generated[6] == 61
        _, short = run("turbo", 64, 12, speculative=spec, think_limit=192)
        assert short == generated
    # The first window ends at 29. After forcing the marker at 35, keep
    # 48 or more visible tokens balanced and switch at the next commit.
    _, forced = run("turbo", 256, 99, speculative=True, think_limit=35,
                    switch_at=[("balanced", 0), ("turbo", 29), ("balanced", 36), ("turbo", 85)])
    assert forced == list(range(35)) + list(range(60, 124))
    # A natural marker (60) in the middle of a draft must discard its
    # uncommitted suffix. Regenerate that suffix with the broader policy.
    _, natural = run("turbo", 256, 148, speculative=True, think_limit=70, natural=True,
                     switch_at=[("balanced", 0), ("turbo", 29), ("balanced", 61), ("turbo", 110)])
    assert natural == list(range(148))
    out = server.Output(True, set(), [], lambda delta: None)
    out.feed("First sentence.")
    assert not server.thought_boundary(out, 143, 192)
    assert server.thought_boundary(out, 144, 192)
    out.feed(" More")
    assert not server.thought_boundary(out, 190, 192)
    assert server.thought_boundary(out, 192, 192)
    out.feed(" 3.")
    assert not server.thought_boundary(out, 180, 192)
    out.feed("14\n")
    assert server.thought_boundary(out, 180, 192)
    # Stochastic permuted-phrase loop (non-contiguous 8-gram repeats)
    phrase = [10, 11, 12, 13, 14, 15, 16, 17]
    permuted = phrase + [101] + phrase + [102] + phrase + [103] + phrase
    assert server.loop_guard(permuted, False) == ([101, 102, 103], False)
    assert server.loop_guard(permuted, True) == (None, False)
    assert server.loop_guard(permuted + [104] + phrase + [105] + phrase + [106] + phrase, False) == (None, True)
    print("Repetition penalty, loop guard, speculative commits and exact greedy parity PASS")
