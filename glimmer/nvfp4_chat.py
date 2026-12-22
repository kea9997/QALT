"""Local text tokenizer and streaming terminal for the Windows Glimmer engine."""

import json
import locale
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer


def ui(ko, en):
    lang = os.getenv("QALT_LANG") or locale.getlocale()[0] or ""
    return ko if lang.lower().startswith("ko") else en


@lru_cache(maxsize=2)
def text_tokenizer(path):
    # Both the chat renderer and the decoder read the same immutable vocabulary.
    return Tokenizer.from_file(str(path))


class TextTokenizer:
    """Render the supplied Muse chat template, without importing the model stack."""

    def __init__(self, path):
        path = Path(path)
        self.tokenizer = text_tokenizer(path / "tokenizer.json")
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
        self,
        messages,
        *,
        reasoning_effort,
        add_generation_prompt=True,
        tokenize=False,
        tools=None,
    ):
        value = self.template.render(
            messages=messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            add_generation_prompt=add_generation_prompt,
            **self.special,
        )
        return self.encode(value) if tokenize else value

    def encode(self, text, add_special_tokens=False):
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, ids, skip_special_tokens=False):
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


# The additional instruction is part of the measured input, never a change
# to the user's message. Respect explicit length and exact-format requests.
# A restriction on the answer is different from a quantity or attribute
# in the question ("exactly two", "the only witness").
_EXPLICIT = re.compile(
    r"\b(?:verbatim|detailed|comprehensive|in detail|no explanation)\b"
    r"|\b(?:answer|respond|write|output|return|reply|give|provide|print|say|list)"
    r"\s+(?:(?:with|in|using|me)\s+)?(?:only|just|exactly)\b"
    r"|\b(?:only|just|exactly)\s+(?:(?:a|the|one|single)\s+)*"
    r"(?:digits?|integers?|numbers?|words?|json|csv|answer|result|code)\b"
    r"|\b(?:only|exactly)[.!\s]*\Z"
    r"|\d+\s*(?:자|글자|단어|words?\b|characters?\b)"
    r"|[가-힣]만\s*(?:숫자|답|말해|써|적어|알려|출력|보여|반환|표시|제시|형식|[a-z]{2}:)"
    r"|자세히|상세히|길게|상세한|그대로",
    re.IGNORECASE,
)
_EXPLAIN = re.compile(
    r"\b(?:briefly explain|explain briefly|(?:short|brief) explanation)\b"
    r"|(?:짧게|간단히|간략히)\s*(?:이유|설명|풀이)",
    re.IGNORECASE,
)
_IMPLEMENT = re.compile(
    r"\b(?:implement|write|build|show|give|create|define|provide)\b|작성|만들|구현|보여",
    re.IGNORECASE,
)
_ABSTRACTION = re.compile(
    r"(?a:\b(?:iterator|generator|parser|encoder|decoder|serializer|deserializer|"
    r"class|struct|trait|interface|dataclass|codable|decodable|encodable|record)\b)"
    r"|클래스|구조체|반복자|이터레이터|생성기|파서|직렬화|역직렬화|인코더|디코더|인터페이스",
    re.IGNORECASE,
)
# Require programming context for overloaded terms such as class and record.
_PROGRAMMING = re.compile(
    r"(?a:\b(?:code|coding|function|method|compiler|python|rust|swift|java|kotlin|"
    r"scala|javascript|typescript|csharp|golang|ruby|php|cpp|json|api|dataclass|"
    r"iterator|parser|serializer|deserializer|codable|decodable|encodable)\b)"
    r"|C\+\+|C#|코드|함수|메서드|파이썬|자바|스위프트|직렬화|반복자|구조체",
    re.IGNORECASE,
)
_CODE = (
    "Produce the shortest correct solution using standard library idioms. Prefer a "
    "small function returning a composed iterator or expression. Avoid manual loops, "
    "custom types and boilerplate unless required. Give one minimal code block, "
    "including any requested assertions or examples."
)
_REASON = (
    "Answer in the user's language in at most two sentences. State the result and "
    "briefly explain why it follows, including the key calculation. Never give just "
    "the final answer when asked to explain."
)
_BRIEF = (
    "Write only the requested result in the user's language. Be concise: 50 words "
    "or 110 Korean characters unless the user specifies a length. Use one short "
    "phrase per list item. No introductions, extra tips or closing. Honor every "
    "constraint, count and unit exactly. Do not invent facts, numbers, benefits or "
    "policies. Keep the requested subject and measure unchanged. For code give a "
    "single minimal runnable block with any requested tests, stating necessary "
    "assumptions in comments."
)
_DATA = (
    " For datasets, define fields and suggest checks without assuming they passed. "
    "Distinguish counting unique entities from summing a metric. Use actual "
    "calendar dates for calendar logic."
)


def concise_instruction(text):
    # Inspect the request, not arbitrary rows in the body of a dataset.
    request = text[-512:]
    if _EXPLAIN.search(request):
        return _REASON
    if (
        _IMPLEMENT.search(request)
        and _ABSTRACTION.search(request)
        and _PROGRAMMING.search(request)
    ):
        return _CODE
    data = (
        text.count("\n") >= 4 and any(text.count(sep) >= 4 for sep in ("|", "\t", ","))
    ) or re.search(r"\bsql\w*\b", text, re.IGNORECASE)
    return _BRIEF + (_DATA if data else "")


def prepare_request(
    tok, messages, effort, limit, *, concise=False, tools=None, ctx=None
):
    """Render once for normal requests. Leave custom systems and tools untouched."""
    short = (
        concise
        and not tools
        and effort == "low"
        and 128 <= limit <= 256
        and len(messages) == 1
        and messages[0]["role"] == "user"
    )
    if short:
        text = messages[0]["content"]
        short = isinstance(text, str) and not (
            _EXPLICIT.search(text[:512]) or _EXPLICIT.search(text[-512:])
        )
    if short:
        style = concise_instruction(text)
        ids = tok.apply_chat_template(
            [{"role": "system", "content": style}, *messages],
            reasoning_effort=effort,
            tokenize=True,
        )
        if ctx is None or len(ids) + limit <= ctx:
            return ids, True
    return tok.apply_chat_template(
        messages, tools=tools, reasoning_effort=effort, tokenize=True
    ), False


class VisibleStream:
    def __init__(self, tok, prefix=None):
        self.tok = tok
        self.prefix = prefix or []
        self.sent = ""
        self.first = None
        self.start = time.perf_counter()

    def __call__(self, ids):
        from .__main__ import answer

        # Wait for a complete UTF-8 character and an explicit final channel.
        text = answer(self.tok, self.prefix + ids).rstrip("\ufffd")
        if len(text) > len(self.sent) and text.startswith(self.sent):
            if self.first is None:
                self.first = time.perf_counter() - self.start
            print(text[len(self.sent) :], end="", flush=True)
            self.sent = text


def prepare_chat(engine, ids):
    # For short follow-ups, keep the wider (>64 rows) projection path.
    # Retain the earlier KV and let prefix_length check equality and coverage.
    # Raw token continuations deliberately bypass this limit.
    if len(ids) <= 512:
        engine.previous = engine.previous[: max(0, len(ids) - 65)]


def interact(engine, tok, args):
    from .__main__ import answer
    from .nvfp4 import STOP

    messages = []
    pending = None
    if args.chat:
        print(
            ui(
                "QALT 준비 완료 · /continue 이어쓰기 · /reset 새 대화 · /exit 종료",
                "Ready · /continue resume · /reset new chat · /exit quit",
            ),
            flush=True,
        )
    while True:
        if args.chat:
            try:
                text = input(ui("\n나 > ", "\nYou > ")).strip()
            except EOFError:
                return
            if text == "/exit":
                return
            if text == "/reset":
                pending = None
                messages.clear()
                engine.clear_prefix()
                continue
            if not text:
                continue
        else:
            text = args.prompt
        if args.chat and text == "/continue":
            if pending is None:
                print(
                    ui(
                        "이어서 생성할 답변이 없습니다.",
                        "No unfinished answer to continue.",
                    )
                )
                continue
            request, prompt, prefix = pending
            short = False
        else:
            request = messages + [{"role": "user", "content": text}]
            prompt, short = prepare_request(
                tok,
                request,
                args.effort,
                args.limit,
                concise=getattr(args, "concise", False),
                ctx=engine.ctx,
            )
            prefix = []
        ids = prompt + prefix
        if len(ids) + args.limit > engine.ctx:
            if not args.chat:
                raise ValueError("Prompt and generation exceed --ctx")
            print(
                ui(
                    "문맥 한도를 넘었습니다. /reset 으로 새 대화를 시작하세요.",
                    "Context full. Use /reset to start a new chat.",
                )
            )
            continue
        if args.chat:
            print("QALT > ", end="", flush=True)
        if args.chat and not prefix:
            prepare_chat(engine, ids)
        stream = VisibleStream(tok, prefix)
        if prefix:
            stream.sent = answer(tok, prefix).rstrip("\ufffd")
        tokens, stats = engine.generate(
            ids,
            args.limit,
            on_tokens=stream,
            reuse=args.chat,
            concise=short,
        )
        tokens = prefix + tokens
        print(flush=True)
        visible = answer(tok, tokens)
        pending = None
        if tokens[-1] not in STOP:
            if args.chat:
                pending = request, prompt, tokens
                print(
                    ui(
                        "생성 한도에 도달했습니다. /continue 로 이어서 받을 수 있습니다.",
                        "Output limit reached. Type /continue to resume.",
                    ),
                    file=sys.stderr,
                )
            else:
                print(
                    ui(
                        "답변이 끝나기 전에 생성 한도에 도달했습니다. --limit 값을 늘려 주세요.",
                        "Output limit reached. Increase --limit.",
                    ),
                    file=sys.stderr,
                )
        elif not visible:
            print(
                ui(
                    "표시할 답변을 생성하지 못했습니다.",
                    "The model returned no visible answer.",
                ),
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
