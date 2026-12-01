"""Build one word-aligned training record from a span of real Khmer words.

A record is ``{"w": [[typed, khmer, tag], ...], "src": ..., "p": persona}``. `tag` says what the
model must do with the typed token: CONVERT it to `khmer`, KEEP it as typed (English, brands), or
PASS it through by rule (numbers, punctuation). Because typing is generated word by word, the
alignment between typed words and Khmer words is exact, including glued and split words:

* glued:  ["nhjg", "ខ្ញុំចង់", CONVERT]            one typed token, several Khmer words
* split:  ["or", "អរគុណ", CONVERT], ["kun", "", CONVERT]   the first part carries the Khmer
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field

from ..tokens import CONVERT, KEEP, PASS
from . import noise
from .resources import Resources
from .romanizer import PERSONAS, Typist

_KHMER_WORD = re.compile(r"^[ក-៓៝]+$")
_LATIN_WORD = re.compile(r"^[A-Za-z]+(?:['’][A-Za-z]+)*$")
_NUMBER = re.compile(r"^[\d០-៩][\d០-៩.,:/%-]*$")
_KHMER_DIGITS = {0x17E0 + i: str(i) for i in range(10)}
_PUNCT = {"។": ".", "៕": ".", "៖": ":", "!": "!", "?": "?", ",": ",", ".": ".", ":": ":", "(": "(", ")": ")"}
REPEAT = "ៗ"


@dataclass
class GenConfig:
    """Knobs of one data stage. Probabilities are per word unless stated otherwise."""

    personas: dict[str, float] = field(
        default_factory=lambda: {"formal": 8, "careful": 32, "mixed": 40, "lazy": 20})
    max_words: int = 16
    short_share: float = 0.5        # share of pieces of 1-6 words (the rest go up to max_words)
    abbreviate: dict[str, float] = field(
        default_factory=lambda: {"formal": 0, "careful": 0.01, "mixed": 0.06, "lazy": 0.2})
    typo: dict[str, float] = field(
        default_factory=lambda: {"formal": 0, "careful": 0.005, "mixed": 0.015, "lazy": 0.03})
    glue: float = 0.04              # join this word to the next one
    split: float = 0.02             # split a long typed word in two
    stretch: float = 0.02           # per piece: stretch the last letter of the last word
    english: float = 0.12           # per piece: insert an English chat word
    brand: float = 0.08             # per piece: insert a brand name
    place: float = 0.05             # per piece: insert a place name
    lower_brand: float = 0.5        # brands typed in lower case
    capitalize_first: float = 0.08  # phone keyboards capitalize the first letter
    drop_punct: float = 0.6         # chat rarely has punctuation


def classify(token: str) -> str:
    if _KHMER_WORD.match(token):
        return "km"
    if token == REPEAT:
        return "repeat"
    if _NUMBER.match(token):
        return "number"
    if _LATIN_WORD.match(token):
        return "latin"
    return "punct" if token in _PUNCT else "other"


def romanizable_spans(tokens: list[str], typist: Typist) -> list[tuple[int, int]]:
    """Maximal runs [start, end) of tokens the generator can handle (every Khmer word is spellable)."""
    spans, start = [], None
    for i, tok in enumerate(tokens + ["\x00"]):
        kind = classify(tok) if tok != "\x00" else "other"
        ok = kind != "other" and (kind != "km" or typist.pronunciation(tok) is not None
                                  or tok in typist.res.chat)
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            spans.append((start, i))
            start = None
    return spans


def make_record(tokens: list[str], res: Resources, cfg: GenConfig, rng: random.Random,
                source: str = "rule") -> dict | None:
    """One record from a span of segmented Khmer text, typed by a freshly sampled typist."""
    name = rng.choices(list(cfg.personas), weights=list(cfg.personas.values()), k=1)[0]
    typist = Typist(res, PERSONAS[name], rng)
    words: list[list] = []
    for i, tok in enumerate(tokens):
        kind = classify(tok)
        if kind == "km":
            typed = typist.spell(tok)
            if typed is None:
                return None
            if len(typed) >= 3 and rng.random() < cfg.abbreviate[name]:
                short = noise.abbreviate(typed, rng)
                if res.reserved.get(short, tok) == tok:     # "nh" may only ever mean ខ្ញុំ
                    typed = short
            if rng.random() < cfg.typo[name]:
                typed = noise.typo(typed, rng)
            words.append([typed, tok, CONVERT])
        elif kind == "repeat" and words and words[-1][2] == CONVERT:
            words.append([words[-1][0], REPEAT, CONVERT])       # "sen sen" -> សិនៗ
        elif kind == "latin":
            words.append([tok, "", KEEP])
        elif kind == "number":
            words.append([tok.translate(_KHMER_DIGITS), "", PASS])
        elif kind == "punct":
            last = i == len(tokens) - 1
            if not (last and tok in "។៕") and rng.random() >= cfg.drop_punct:
                words.append([_PUNCT[tok], "", PASS])
    if not any(w[2] == CONVERT for w in words):
        return None
    _insert_kept(words, res, cfg, rng)
    words = _glue_and_split(words, cfg, rng)
    if rng.random() < cfg.stretch:
        last = max(i for i, w in enumerate(words) if w[2] == CONVERT)
        words[last][0] = noise.stretch(words[last][0], rng)
    if words[0][2] == CONVERT and rng.random() < cfg.capitalize_first:
        words[0][0] = words[0][0].capitalize()
    return {"w": words, "src": source, "p": name}


def _insert_kept(words: list[list], res: Resources, cfg: GenConfig, rng: random.Random) -> None:
    """Insert English words, brands and place names, as chat mixes them in."""
    def at() -> int:
        return rng.randint(0, len(words))

    if res.english and rng.random() < cfg.english:
        words.insert(at(), [rng.choice(res.english), "", KEEP])
    if res.brands and rng.random() < cfg.brand:
        brand = rng.choice(res.brands)
        brand = brand.lower() if rng.random() < cfg.lower_brand else brand
        pos = at()
        for k, part in enumerate(brand.split()):
            words.insert(pos + k, [part, "", KEEP])
    if res.places and rng.random() < cfg.place:
        km, variants = rng.choice(res.places)
        parts = rng.choice(variants).split()
        if rng.random() < 0.4:
            parts = [p.capitalize() for p in parts]
        pos = at()
        for k, part in enumerate(parts):                       # the first part carries the Khmer name
            words.insert(pos + k, [part, km if k == 0 else "", CONVERT])


def _glue_and_split(words: list[list], cfg: GenConfig, rng: random.Random) -> list[list]:
    out: list[list] = []
    glue_next = False
    for typed, km, tag in words:
        plain = tag == CONVERT and typed.isalpha()
        if glue_next and plain and out and out[-1][2] == CONVERT and len(out[-1][0]) + len(typed) <= 24:
            out[-1][0] += typed
            out[-1][1] += km
        elif plain and km and len(typed) >= 6 and rng.random() < cfg.split:
            cut = rng.randint(2, len(typed) - 2)
            out.extend([[typed[:cut], km, CONVERT], [typed[cut:], "", CONVERT]])
        else:
            out.append([typed, km, tag])
        glue_next = plain and bool(km) and rng.random() < cfg.glue
    return out


def sample_window(n: int, cfg: GenConfig, rng: random.Random) -> tuple[int, int]:
    """A random window [start, end) inside a span of n tokens: half short pieces, half longer ones."""
    hi = 6 if rng.random() < cfg.short_share else cfg.max_words
    length = min(n, rng.randint(1, hi))
    start = rng.randint(0, n - length)
    return start, start + length
