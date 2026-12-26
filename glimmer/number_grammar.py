"""Optional constrained greedy decoding of a single signed decimal in Muse chat."""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

# Conservative, terminal instructions only. A mention inside a document or a
# request for several values, a unit or structured output must not trigger it.
_ONLY = re.compile(
    r"(?:숫자만\s*(?:(?:답해|알려|적어|출력해|써|말해|보여)\s*(?:줘|주세요|주십시오)?|출력|답변|답)?"
    r"|(?:return|output|give|reply with|provide)\s+(?:only (?:the |a )?(?:number|integer|digits)|(?:the |a )?(?:bare )?(?:number|integer) (?:only|without units))"
    r"|\b(?:digits|number|integer) only)[\s.!?。]*\Z",
    re.IGNORECASE,
)
_CONFLICT = re.compile(
    r"(?:[%％]|퍼센트|기호|단위)\s*(?:기호|표시|를|을|도|까지|와|와 함께|포함|붙|넣|표기|함께|써|쓰|추가)"
    r"(?!\s*없이)|(?:include|including|with|append)\s+(?:the |a )?(?:units?|%|percent sign)"
    r"|각각|여러\s*(?:개|숫자)|목록|배열|한\s*줄씩|구분해|분수로|JSON|CSV|\blist\b|\bper line\b",
    re.IGNORECASE,
)
_USER = "<|start|>user<|message|>"
_ASSISTANT = (200008, 200022, 140680)
# These are framing IDs from the same pinned Muse vocabulary as STOP.
_FRAME = (328, 76976, 200023)
_BOUNDARY = (200007, 200022, 140680)


def wants_number(text):
    return bool(_ONLY.search(text) and not _CONFLICT.search(text))


@lru_cache(maxsize=2)
def vocabulary(path):
    from .nvfp4_chat import text_tokenizer

    tokenizer = text_tokenizer(path)
    # The pinned tokenizer encodes ASCII digits in runs of one to three.
    digits = frozenset(
        i
        for piece, i in tokenizer.get_vocab().items()
        if re.fullmatch("[0-9]{1,3}", piece)
    )
    if tokenizer.encode(" to=user<|message|>", add_special_tokens=False).ids != list(
        _FRAME
    ):
        raise ValueError("Unexpected Muse chat frame")
    return tokenizer, digits


class NumberGrammar:
    """Mask only the user frame. Ordinary accepted tokens need no logit copy."""

    def __init__(self, digits):
        self.digits = digits
        self.state = "start"
        self.header = []
        self.active = False
        self.reselections = 0

    @classmethod
    def for_prompt(cls, vocab, prompt):
        if not vocab:
            return None
        tokenizer, digits = vocab
        # Resume a partially generated frame from the actual tokens, including
        # split UTF-8 byte pieces. Never retokenize previous model output.
        cut = len(prompt) - 3
        if tuple(prompt[-3:]) != _ASSISTANT:
            cut = next((i for i in range(cut, -1, -1) if prompt[i] == 200008), -1)
            if cut < 0 or tuple(prompt[cut : cut + 3]) != _ASSISTANT:
                return None
        # Require an entire, unambiguous last user message in the short tail.
        request = tokenizer.decode(
            list(prompt[max(0, cut - 512) : cut]), skip_special_tokens=False
        )
        if _USER not in request:
            return None
        user = request.rsplit(_USER, 1)[1]
        if "<|" in user or not wants_number(user):
            return None
        grammar = cls(digits)
        for token in prompt[cut + 3 :]:
            if not grammar.consume(token):
                return None
        return grammar

    def allowed(self):
        if self.state == "start":
            return (23, 25)  # plus or minus
        if self.state == "whole":
            return (26, 200008, 200001)  # decimal point or end
        if self.state == "fraction":
            return (200008, 200001)
        return ()

    def consume(self, token):
        if not self.active:
            self.header.append(token)
            if len(self.header) > 6:
                self.header.pop(0)
            key = tuple(self.header)
            self.active = key == _FRAME or key == _BOUNDARY + _FRAME
            return True
        if token in self.digits:
            self.state = "fraction" if self.state in ("point", "fraction") else "whole"
        elif token not in self.allowed():
            return False
        elif token == 26:
            self.state = "point"
        elif token in (23, 25):
            self.state = "sign"
        return True

    def select(self, logits):
        allowed = np.array(sorted(self.digits.union(self.allowed())), dtype=np.int32)
        winner = int(allowed[np.argmax(logits[allowed])])
        self.reselections += 1
        if not self.consume(winner):
            raise RuntimeError("Invalid constrained token")
        return winner


_VOCAB_CACHE = {}


def load_vocabulary(model):
    path = Path(model) / "tokenizer.json"
    if not path.is_file():
        return None
    st = path.stat()
    cache_key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    if cache_key not in _VOCAB_CACHE:
        _VOCAB_CACHE[cache_key] = vocabulary(path)
    return _VOCAB_CACHE[cache_key]
