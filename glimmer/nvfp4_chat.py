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

from .host_prefix import MIN_TOKENS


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

        def tojson(
            x, ensure_ascii=False, indent=None, separators=None, sort_keys=False
        ):
            # Match Hugging Face apply_chat_template: preserve UTF-8, key order
            # and raw punctuation instead of Jinja's HTML-safe ASCII escaping.
            return json.dumps(
                x,
                ensure_ascii=ensure_ascii,
                indent=indent,
                separators=separators,
                sort_keys=sort_keys,
            )

        env.filters["tojson"] = tojson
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
_CLASS_REQUEST = re.compile(r"(?a:\bclass\b)|클래스", re.IGNORECASE)
_WEB_SNIPPET = re.compile(r"(?a:\b(?:css|html)\b)", re.IGNORECASE)
_JSON_EXPORT = re.compile(r"(?a:\bjson\b)", re.IGNORECASE)
_SKETCH = re.compile(
    r"짧은\s*(?:콩트|희극|극본|대본|연극|상황극)|\bshort (?:skit|sketch)\b",
    re.IGNORECASE,
)
_SNIPPET = (
    "Give a compact idiomatic implementation as a single code block. Avoid type "
    "annotations unless required. Use the fewest methods needed. Include examples "
    "or tests only when requested."
)
_WEB = (
    "Give one minimal working HTML/CSS fragment. Include only the necessary styles "
    "and one representative item unless more are requested. Omit document boilerplate "
    "and explanation. Preserve accessibility."
)
_RECORD_CODE = (
    "Give only a short complete function taking the supplied lines as input. "
    "Parse the actual format. Prefer a single pass, short variable names and "
    "standard library operations. No setup, example data, comments or explanation."
)
_RECORD_JSON = (
    "Output only the requested valid minified JSON. Preserve all requested records, "
    "field names, values, numeric types and order. No whitespace outside strings, "
    "no markdown or explanation."
)
_STANZAS = (
    "Write only the poem, in the requested language. Use vivid, spare lines with "
    "no title or explanation. Unless the user specifies otherwise, use two short "
    "lines per stanza, up to five words per line. Respect all counts and forbidden words."
)
_PARAGRAPHS = (
    "Write exactly the requested number of paragraphs in the user's language. "
    "Separate them with blank lines. One short sentence each, no headings or commentary."
)
_SENSORY = (
    "Write a single vivid sentence in the user's language, using only the requested "
    "senses. Use concrete details, no labels, no list and no explanation. Respect "
    "explicit lengths."
)
_SHORT_SCENE = (
    "Give only a short comic scene, in the user's language and cultural context. "
    "Keep the requested period and place. Use at most four lines of dialogue "
    "ending with a surprising and funny misunderstanding."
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


def _compact_format(request, records):
    """Reserve space for the requested artifact without dropping requirements."""
    if re.search(
        r"\b(?:explain|tutorial|compare|discuss|why|troubleshoot)\b|설명|비교|이유|해설",
        request,
        re.IGNORECASE,
    ):
        return None
    writing = re.search(
        r"써|작성|만들|지어|\b(?:write|create|compose|give|draft)\b",
        request,
        re.IGNORECASE,
    )
    if writing and re.search(
        r"\bstanzas?\b|(?:\d+|두|세|네|다섯)\s*연(?:짜리|으로|의)\s*시",
        request,
        re.IGNORECASE,
    ):
        return _STANZAS
    if (
        writing
        and re.search(
            r"(?:\d+|한|두|세|네|다섯|여섯)\s*문단|\b(?:\d+|one|two|three|four|five|six)[ -]paragraphs?\b",
            request,
            re.IGNORECASE,
        )
        and not re.search(r"문장|\bsentences?\b", request, re.IGNORECASE)
    ):
        return _PARAGRAPHS
    if (
        re.search(r"묘사|\bdescribe\b", request, re.IGNORECASE)
        and re.search(
            r"촉감|후각|청각|미각|시각적|냄새|소리만|\b(?:smells?|sounds?|touch|taste|texture)\b",
            request,
            re.IGNORECASE,
        )
        and not re.search(
            r"문장|문단|\b(?:sentences?|paragraphs?)\b", request, re.IGNORECASE
        )
    ):
        return _SENSORY
    if writing and _SKETCH.search(request):
        return _SHORT_SCENE
    if _WEB_SNIPPET.search(request) and re.search(
        r"\b(?:make|create|use|build|show|write|provide)\b|만들|작성|구현|보여",
        request,
        re.IGNORECASE,
    ):
        return _WEB
    if records:
        task = request
        if (
            _JSON_EXPORT.search(task)
            and re.search(
                r"\b(?:convert|return|export|format|output)\b|변환|출력|바꿔",
                task,
                re.IGNORECASE,
            )
            and not _IMPLEMENT.search(task)
        ):
            return _RECORD_JSON
        if (
            _IMPLEMENT.search(task)
            and _PROGRAMMING.search(task)
            and not _ABSTRACTION.search(task)
        ):
            return _RECORD_CODE
    if (
        _CLASS_REQUEST.search(request)
        and _IMPLEMENT.search(request)
        and _PROGRAMMING.search(request)
        and not re.search(r"\bdata\s+class\b", request, re.IGNORECASE)
    ):
        return _SNIPPET
    return None


def concise_instruction(text, *, compact_formats=True):
    # Inspect the instruction after tabular records, not arbitrary field values.
    request = text[-512:]
    if _EXPLAIN.search(request):
        return _REASON
    records = text.count("\n") >= 4 and any(
        text.count(sep) >= 4 for sep in ("|", "\t", ",")
    )
    if compact_formats:
        hint = _compact_format(
            request.rstrip().split("\n")[-1] if records else request, records
        )
        if hint:
            return hint
    if (
        _IMPLEMENT.search(request)
        and _ABSTRACTION.search(request)
        and _PROGRAMMING.search(request)
    ):
        return _CODE
    data = records or re.search(r"\bsql\w*\b", text, re.IGNORECASE)
    return _BRIEF + (_DATA if data else "")


def _expand_image_placeholders(text, image_token_counts):
    if not image_token_counts:
        return text
    marker = "<|patch|>"
    parts = text.split(marker)
    if len(parts) - 1 != len(image_token_counts):
        raise ValueError(
            f"Image placeholder mismatch: template has {len(parts) - 1}, got {len(image_token_counts)}"
        )
    out = [parts[0]]
    for count, tail in zip(image_token_counts, parts[1:]):
        if type(count) is not int or count <= 0:
            raise ValueError("Invalid image token count")
        out.append(f"<|image_start|>{marker * count}<|image_end|>")
        out.append(tail)
    return "".join(out)


def prepare_request(
    tok,
    messages,
    effort,
    limit,
    *,
    concise=False,
    tools=None,
    ctx=None,
    compact_formats=True,
    image_token_counts=None,
):
    """Render once for normal requests. Leave custom systems and tools untouched."""
    has_images = bool(image_token_counts)
    short = (
        concise
        and not tools
        and not has_images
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
        style = concise_instruction(text, compact_formats=compact_formats)
        ids = tok.apply_chat_template(
            [{"role": "system", "content": style}, *messages],
            reasoning_effort=effort,
            tokenize=True,
        )
        if ctx is None or len(ids) + limit <= ctx:
            return ids, True
    if has_images:
        rendered = tok.apply_chat_template(
            messages, tools=tools, reasoning_effort=effort, tokenize=False
        )
        return tok.encode(
            _expand_image_placeholders(rendered, image_token_counts)
        ), False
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
    if len(ids) <= 512 and not (
        getattr(engine, "host_prefix", None) is not None
        and len(engine.previous) >= MIN_TOKENS
    ):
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
