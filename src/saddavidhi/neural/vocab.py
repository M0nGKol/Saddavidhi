"""Vocabularies: typed letters, Khmer characters and the factored syllable slots."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from ..khmer.syllables import Syllable, factor_word

PAD, BOS, EOS, UNK = 0, 1, 2, 3
KEEP_SYMBOL = 4            # only used by the "no keep head" ablation: the decoder emits it instead
N_SPECIAL = 5

ASCII = "".join(chr(c) for c in range(0x20, 0x7F))
KHMER = "".join(chr(c) for c in range(0x1780, 0x17EA) if not 0x17DE <= c <= 0x17DF)
WORD_LETTERS = "abcdefghijklmnopqrstuvwxyz'"
CASE_LOWER, CASE_TITLE, CASE_UPPER = 0, 1, 2


class CharVocab:
    """A fixed alphabet with the special ids in front."""

    def __init__(self, alphabet: str):
        self.itos = alphabet
        self.stoi = {ch: i + N_SPECIAL for i, ch in enumerate(alphabet)}

    def __len__(self) -> int:
        return len(self.itos) + N_SPECIAL

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(ch, UNK) for ch in text]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.itos[i - N_SPECIAL] for i in ids if i >= N_SPECIAL)


WORD_VOCAB = CharVocab(WORD_LETTERS)            # source of the word-syllable model (lower-cased words)
BASELINE_SRC = CharVocab(ASCII)                 # source of the baseline (the raw piece)
BASELINE_TGT = CharVocab(ASCII + KHMER)         # target of the baseline (Khmer plus copied text)
BASE_VOCAB = CharVocab(KHMER + ASCII)           # base slot: any Khmer character, ASCII as a raw fallback


def word_features(word: str, max_chars: int) -> tuple[list[int], int]:
    """Letter ids of a typed word (lower-cased, truncated) and its capitalization class."""
    case = CASE_LOWER if word.islower() else CASE_TITLE if word[1:].islower() or len(word) == 1 else CASE_UPPER
    return WORD_VOCAB.encode(word.lower().replace("’", "'")[:max_chars]), case


@dataclass
class SyllableVocab:
    """Slot vocabularies. Index 0 of `sub`, `vowel` and `mark` is the empty string (nothing there)."""

    sub: list[str]
    vowel: list[str]
    mark: list[str]

    def __post_init__(self) -> None:
        self._sub = {s: i for i, s in enumerate(self.sub)}
        self._vowel = {s: i for i, s in enumerate(self.vowel)}
        self._mark = {s: i for i, s in enumerate(self.mark)}

    @property
    def sizes(self) -> tuple[int, int, int, int]:
        return len(BASE_VOCAB), len(self.sub), len(self.vowel), len(self.mark)

    @classmethod
    def build(cls, words: Iterable[str], min_count: int = 5) -> SyllableVocab:
        counts = {"sub": Counter(), "vowel": Counter(), "mark": Counter()}
        for word in words:
            for syl in factor_word(word):
                for slot in counts:
                    value = getattr(syl, slot)
                    if value:
                        counts[slot][value] += 1
        keep = {slot: [""] + sorted(v for v, n in c.items() if n >= min_count) for slot, c in counts.items()}
        return cls(keep["sub"], keep["vowel"], keep["mark"])

    def encode(self, word: str, factored: bool = True) -> list[tuple[int, int, int, int]]:
        """Decoder steps of a Khmer string. A cluster with a slot value outside the vocabulary is
        written as raw characters, so nothing is ever lost."""
        steps: list[tuple[int, int, int, int]] = []
        for syl in factor_word(word):
            ids = (self._sub.get(syl.sub), self._vowel.get(syl.vowel), self._mark.get(syl.mark))
            if factored and None not in ids:
                steps.append((BASE_VOCAB.stoi.get(syl.base, UNK), *ids))
            else:
                steps.extend((BASE_VOCAB.stoi.get(ch, UNK), 0, 0, 0) for ch in syl.text())
        return steps

    def decode(self, steps: Iterable[tuple[int, int, int, int]]) -> str:
        out = []
        for base, sub, vowel, mark in steps:
            if base < N_SPECIAL:
                continue
            out.append(Syllable(BASE_VOCAB.itos[base - N_SPECIAL], self.sub[sub], self.vowel[vowel],
                                self.mark[mark]).text())
        return "".join(out)

    def to_json(self) -> str:
        return json.dumps({"sub": self.sub, "vowel": self.vowel, "mark": self.mark}, ensure_ascii=False)

    @classmethod
    def from_json(cls, text: str) -> SyllableVocab:
        return cls(**json.loads(text))
