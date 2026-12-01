"""Split Khmer text into orthographic clusters and factor each cluster into four slots.

A cluster is one base character (consonant or independent vowel) plus everything written around
it: subscript consonants, a dependent vowel and signs. The syllable decoder emits one cluster per
step by predicting the four slots of `Syllable`, so a word such as ខ្ញុំ is a single step instead
of five characters.

`factor_cluster` only returns a factored form when `Syllable.text()` rebuilds the input exactly.
Anything else (unusual orderings, stray signs, non-Khmer characters) falls back to one "raw" step
per character, so every string round-trips: ``"".join(s.text() for s in factor_word(w)) == w``.
"""

from __future__ import annotations

from dataclasses import dataclass

COENG = "្"
ROBAT = "៌"
SHIFTERS = "៉៊"
_LEADING_MARKS = ROBAT + SHIFTERS


def is_base(ch: str) -> bool:
    """Consonants (U+1780-17A2) and independent vowels (U+17A3-17B3)."""
    return "ក" <= ch <= "ឳ"


def is_vowel(ch: str) -> bool:
    return "ា" <= ch <= "ៅ"


def is_mark(ch: str) -> bool:
    return ("ំ" <= ch <= "៑") or ch == "៝"


def is_khmer_letter(ch: str) -> bool:
    return is_base(ch) or is_vowel(ch) or is_mark(ch) or ch == COENG


@dataclass(frozen=True)
class Syllable:
    """One decoder step. `sub`, `vowel` and `mark` are empty for a raw (single character) step."""

    base: str
    sub: str = ""
    vowel: str = ""
    mark: str = ""

    def text(self) -> str:
        """Rebuild the cluster in khnormal order: base, robat, subscripts, shifter, vowel, signs."""
        if not (self.sub or self.vowel or self.mark):
            return self.base
        lead_robat = ROBAT if ROBAT in self.mark else ""
        shifter = "".join(c for c in self.mark if c in SHIFTERS)
        tail = "".join(c for c in self.mark if c not in _LEADING_MARKS)
        return self.base + lead_robat + self.sub + shifter + self.vowel + tail


def split_clusters(text: str) -> list[str]:
    """Split into clusters. Characters that cannot start or extend a cluster stand alone."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        j = i + 1
        if is_base(ch):
            while j < n:
                c = text[j]
                if c == COENG and j + 1 < n and is_base(text[j + 1]):
                    j += 2
                elif is_vowel(c) or is_mark(c):
                    j += 1
                else:
                    break
        out.append(text[i:j])
        i = j
    return out


def factor_cluster(cluster: str) -> Syllable | None:
    """Factored form of one cluster, or None when the slots cannot rebuild it exactly."""
    if not cluster or not is_base(cluster[0]):
        return None
    sub, vowel, mark = [], [], []
    i, n = 1, len(cluster)
    while i < n:
        c = cluster[i]
        if c == COENG and i + 1 < n:
            sub.append(cluster[i:i + 2])
            i += 2
            continue
        (vowel if is_vowel(c) else mark).append(c)
        i += 1
    syl = Syllable(cluster[0], "".join(sub), "".join(vowel), "".join(mark))
    return syl if syl.text() == cluster else None


def factor_word(word: str) -> list[Syllable]:
    """Decoder steps for a Khmer string. Unfactorable clusters become one raw step per character."""
    steps: list[Syllable] = []
    for cluster in split_clusters(word):
        syl = factor_cluster(cluster)
        if syl is None:
            steps.extend(Syllable(ch) for ch in cluster)
        else:
            steps.append(syl)
    return steps
