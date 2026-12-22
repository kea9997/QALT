"""Local text tokenizer and streaming terminal for the Windows Glimmer engine."""

import json
import sys
import time
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


class TextTokenizer:
    """Render the supplied Muse chat template, without importing the model stack."""

    def __init__(self, path):
        path = Path(path)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        config = json.loads((path / "tokenizer_config.json").read_text(encoding="utf8"))
        self.special = {k: config[k] for k in ("bos_token", "eos_token")}
        template = (path / "chat_template.jinja").read_text(encoding="utf8")
        # These tags only collect assistant spans, unused for generation.
        template = template.replace("{%- generation %}", "{%- if true %}").replace(
            "{%- endgeneration %}", "{%- endif %}"
        )
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"]
        )

        def fail(msg):
            raise ValueError(msg)

        env.globals.update(strftime_now=time.strftime, raise_exception=fail)
        self.template = env.from_string(template)

    def apply_chat_template(
        self, messages, *, reasoning_effort, add_generation_prompt=True, tokenize=False
    ):
        value = self.template.render(
            messages=messages,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
            **self.special,
        )
        return self.encode(value) if tokenize else value

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


class VisibleStream:
    def __init__(self, tok):
        self.tok = tok
        self.sent = ""
        self.first = None
        self.start = time.perf_counter()

    def __call__(self, ids):
        from .__main__ import answer

        # Wait for a complete UTF-8 character and an explicit final channel.
        text = answer(self.tok, ids).rstrip("\ufffd")
        if len(text) > len(self.sent) and text.startswith(self.sent):
            if self.first is None:
                self.first = time.perf_counter() - self.start
            print(text[len(self.sent) :], end="", flush=True)
            self.sent = text


def interact(engine, tok, args):
    from .__main__ import answer
    from .nvfp4 import STOP

    messages = []
    if args.chat:
        print("QALT 준비 완료 · /reset 새 대화 · /exit 종료", flush=True)
    while True:
        if args.chat:
            try:
                text = input("\n나 > ").strip()
            except EOFError:
                return
            if text == "/exit":
                return
            if text == "/reset":
                messages.clear()
                engine.clear_prefix()
                continue
            if not text:
                continue
        else:
            text = args.prompt
        request = messages + [{"role": "user", "content": text}]
        ids = tok.apply_chat_template(
            request, reasoning_effort=args.effort, tokenize=True
        )
        if len(ids) + args.limit > engine.ctx:
            if not args.chat:
                raise ValueError("Prompt and generation exceed --ctx")
            print("문맥 한도를 넘었습니다. /reset 으로 새 대화를 시작하세요.")
            continue
        if args.chat:
            print("QALT > ", end="", flush=True)
        stream = VisibleStream(tok)
        tokens, stats = engine.generate(
            ids, args.limit, on_tokens=stream, reuse=args.chat
        )
        print(flush=True)
        visible = answer(tok, tokens)
        if not visible or tokens[-1] not in STOP:
            print(
                "답변이 끝나기 전에 생성 한도에 도달했습니다. --limit 값을 늘려 주세요.",
                file=sys.stderr,
            )
        elif args.chat:
            messages = request + [{"role": "assistant", "content": visible}]
        if args.stats:
            print(
                json.dumps(
                    {**stats, "first_visible_s": stream.first}, ensure_ascii=False
                ),
                file=sys.stderr,
            )
        if not args.chat:
            return
