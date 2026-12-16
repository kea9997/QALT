"""CPU checks for chat sampling, runaway stops and speculative KV commits."""
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import server


def run(preset, period, limit, *, margin=10, temp=0, rp=1., speculative=False):
    # A deterministic decoder which prefers the cyclic continuation over EOS.
    eos = period
    logits = np.zeros(period + 1, dtype=np.float32)
    emitted = []

    def predict(token):
        logits.fill(-100)
        logits[eos] = 10
        logits[(token + 1) % period] = 10 + margin

    predict(-1)
    engine = Mock(args=NS(preset=preset), logits=logits, generic=False, gguf=False,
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
    engine.check.side_effect = server.Engine.check.__get__(engine)
    engine.kv.active.commit.side_effect = lambda ids, *_: emitted.append(ids[1:])
    out = Mock(done=False, calls=[], block=None)
    with patch("qwen_spec.Speculator") as factory, patch("builtins.print"):
        spec = factory.return_value
        spec.batch.side_effect = lambda t, n: [(t+i+1) % period for i in range(min(n, 7))]
        spec.metrics.return_value = {}
        finish, usage, _ = server.Engine.generate(
            engine, [0], out, limit, temp, 1, lambda: None, "test", repetition_penalty=rp)
        if speculative:
            assert sum(len(c.args[0]) for c in spec.commit.call_args_list) == 3*period-1
    assert usage["completion_tokens"] == len(emitted[0])
    return finish, emitted[0]


if __name__ == "__main__":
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
    assert run("fast", 8, 50, margin=9, rp=2.) == ("stop", list(range(8))+[8])
    # Stochastic permuted-phrase loop (non-contiguous 8-gram repeats)
    phrase = [10, 11, 12, 13, 14, 15, 16, 17]
    permuted = phrase + [101] + phrase + [102] + phrase + [103] + phrase
    assert server.loop_guard(permuted, False) == ([101, 102, 103], False)
    assert server.loop_guard(permuted, True) == (None, False)
    assert server.loop_guard(permuted + [104] + phrase + [105] + phrase + [106] + phrase, False) == (None, True)
    print("Repetition penalty, loop guard, speculative commits and exact greedy parity PASS")
