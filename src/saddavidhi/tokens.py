"""Tokenize a typed message, and assemble the converted pieces back into one string.

Only alphabetic words go through a model. Everything else (numbers, emoji, URLs, @mentions,
punctuation, text already in Khmer script) is passed through by rule, so it can never be garbled.
"""

from __future__ import annotations

from dataclasses import dataclass

import regex

CONVERT, KEEP, PASS = 0, 1, 2   # tags of a word-aligned record: model converts / model keeps / rule passes

_TOKEN = regex.compile(
    r"""(?P<url>(?:https?://|www\.)\S+)
      | (?P<mention>[@#][\w.]+)
      | (?P<number>[$€៛]?\d[\d.,:/%-]*\d[%$€៛]?|[$€៛]?\d[%$€៛]?)
      | (?P<word>[A-Za-z]+(?:['’][A-Za-z]+)*)
      | (?P<khmer>[ក-៿​]+)
      | (?P<emoji>(?:\p{Extended_Pictographic}|\p{Emoji_Modifier}|\p{Regional_Indicator}|‍|️)+)
      | (?P<punct>[^\s\w]|_)
      | (?P<other>\w+)""",
    regex.VERBOSE,
)


@dataclass(frozen=True)
class Token:
    text: str
    kind: str          # word | number | url | mention | emoji | punct | khmer | other

    @property
    def is_word(self) -> bool:
        return self.kind == "word"


def tokenize(text: str) -> list[Token]:
    """Tokens of a message, in order. Whitespace is dropped; `assemble` decides the spacing."""
    return [Token(m.group(), m.lastgroup) for m in _TOKEN.finditer(text)]


def assemble(pieces: list[tuple[str, str]]) -> str:
    """Join output pieces into the final string.

    pieces: (text, kind) where kind is "km" (converted Khmer), "punct", or anything else for text
    kept as typed. Khmer words are written together; kept text gets a space on each side; a comma
    becomes a space (Khmer marks a pause with a space); other punctuation attaches to what precedes it.
    """
    out: list[str] = []
    prev = None
    for text, kind in pieces:
        if not text:
            continue
        if kind == "punct":
            if text == ",":
                out.append(" ")
                prev = "space"
                continue
            if text in "([{" and prev not in (None, "space"):
                out.append(" ")
            out.append(text)
            prev = "open" if text in "([{" else "punct"
            continue
        if prev not in (None, "space", "open") and not (kind == "km" and prev == "km"):
            out.append(" ")
        out.append(text)
        prev = kind
    return regex.sub(r" {2,}", " ", "".join(out)).strip()
