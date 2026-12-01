"""Turn a Khmer word into the Latin letters a person might type for it.

The word's pronunciation (Google lexicon) is spelled sound by sound from the tables below. Each
sound has several spellings with weights; a `Typist` picks among them according to a persona and
keeps its own habits within one message, as a real person does. Three facts about the Khmer
spelling are also used, because typists see the script, not only the sound:

* a word-final ស is pronounced /h/ but is mostly typed "s" (ចាស -> "jas");
* a silent word-final រ is often typed (ផ្សារ -> "phsar");
* an aspirated first letter is often typed with "h" even inside a cluster (ថ្ងៃ -> "thngai").
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .resources import Pronunciation, Resources

Options = list[tuple[str, float]]   # (spelling, weight); the first entry is the careful spelling

ONSET: dict[str, Options] = {
    "k": [("k", 10), ("g", 1.5)], "kh": [("kh", 8), ("k", 3)],
    "c": [("ch", 5), ("j", 5), ("c", 0.5)], "ch": [("ch", 8), ("chh", 2)],
    "t": [("t", 10), ("d", 0.7)], "th": [("th", 8), ("t", 3)],
    "p": [("p", 10), ("b", 0.7)], "ph": [("ph", 8), ("p", 3)],
    "ɓ": [("b", 10)], "ɗ": [("d", 10)], "n": [("n", 10)], "m": [("m", 10)],
    "ŋ": [("ng", 10)], "ɲ": [("nh", 8), ("ny", 2), ("y", 0.5), ("gn", 0.3)],
    "j": [("y", 10)], "r": [("r", 10)], "l": [("l", 10)], "s": [("s", 10)], "h": [("h", 10)],
    "w": [("v", 7), ("w", 3)], "f": [("f", 9), ("ph", 1)], "g": [("g", 10)],
    "z": [("z", 8), ("s", 2)], "ʔ": [("", 10)],
}
CODA: dict[str, Options] = {
    "k": [("k", 10), ("g", 0.5)], "t": [("t", 10), ("d", 1)], "p": [("p", 6), ("b", 4)],
    "c": [("ch", 7), ("c", 1), ("j", 1), ("t", 0.5)],
    "n": [("n", 10)], "m": [("m", 10)], "ŋ": [("ng", 10), ("g", 0.5)],
    "ɲ": [("nh", 7), ("n", 2), ("ny", 1)], "j": [("y", 8), ("i", 2)],
    "w": [("v", 4), ("w", 4), ("o", 1.5), ("u", 1)], "l": [("l", 10)],
    "h": [("h", 10), ("", 1)], "ʔ": [("", 9), ("k", 1), ("h", 0.5)],
    "r": [("r", 10)], "s": [("s", 10)], "f": [("f", 10)],
}
VOWEL: dict[str, Options] = {
    "a": [("a", 10)], "aa": [("a", 9), ("ar", 0.6), ("aa", 0.6)],
    "i": [("i", 7), ("e", 3), ("ei", 0.5)], "ii": [("i", 6), ("ee", 1.5), ("y", 1), ("ei", 1), ("ii", 0.5)],
    "u": [("u", 7), ("o", 3)], "uu": [("u", 6), ("ou", 3), ("oo", 1.5)],
    "e": [("e", 9), ("i", 1)], "ee": [("e", 7), ("ey", 1.5), ("ae", 1), ("ei", 0.5)],
    "ɛ": [("e", 8), ("ae", 2)], "ɛɛ": [("ae", 6), ("e", 3), ("ea", 1), ("a", 0.5)],
    "o": [("o", 7), ("u", 4)], "oo": [("o", 7), ("ou", 1.5), ("oo", 1), ("or", 0.5)],
    "ɑ": [("o", 8), ("a", 1.5), ("or", 1)], "ɑɑ": [("or", 6), ("o", 4), ("a", 0.5), ("aw", 0.3)],
    "ɔ": [("o", 8), ("or", 2), ("u", 0.5)], "ɔɔ": [("or", 5), ("o", 5)],
    "ə": [("e", 4), ("i", 2.5), ("u", 2), ("a", 2), ("eu", 1.5), ("er", 1.5)],
    "əə": [("er", 6), ("eu", 3), ("e", 1), ("ue", 0.5)],
    "ɨ": [("eu", 4), ("u", 2.5), ("i", 2), ("e", 1.5), ("oe", 1)],
    "ɨɨ": [("eu", 5), ("ue", 1.5), ("oe", 1.5), ("u", 1)],
    "ae": [("ae", 6), ("e", 3), ("a", 0.7), ("ai", 0.5)],
    "aə": [("er", 5), ("ae", 2), ("eu", 2), ("e", 1.5), ("aer", 0.5)],
    "ao": [("ao", 5), ("o", 3.5), ("or", 1), ("au", 0.5)],
    "ie": [("ea", 5), ("ie", 3), ("ia", 1.5), ("e", 0.5)],
    "iə": [("ea", 4), ("ie", 3), ("ia", 2)], "ea": [("ea", 8), ("ia", 1), ("e", 1)],
    "oa": [("oa", 5), ("o", 2.5), ("ua", 1.5), ("or", 1)],
    "uə": [("uo", 5), ("ou", 2.5), ("ua", 1.5), ("u", 1.5), ("o", 0.5)],
    "ɨə": [("eu", 4), ("oeu", 2), ("ue", 2), ("eua", 1), ("er", 1)],
    "ɛə": [("ea", 6), ("ae", 3)],
}
# Vowel + glide pairs that are spelled as one unit (ទៅ "tov", ថ្ងៃ "thngai", ចៅ "chao").
RIME: dict[tuple[str, str], Options] = {
    ("ɨ", "w"): [("ov", 7), ("ow", 1.5), ("ou", 1.5), ("eo", 0.5)],
    ("a", "j"): [("ai", 5), ("ay", 4), ("ey", 1)],
    ("a", "w"): [("ao", 5), ("av", 3), ("au", 1)],
}
# Onset clusters spelled as one unit (វិទ្យា is typed "vichea" far more often than "vityea").
CLUSTER: dict[tuple[str, str], Options] = {("t", "j"): [("ch", 5), ("ty", 3), ("j", 1)]}

ASPIRATED_LETTERS = set("ខឃឆឈឋឍថធផភ")
ASPIRABLE = {"k": "kh", "t": "th", "p": "ph", "c": "chh"}
SHORT_VOWELS = {"a", "ɑ", "ɔ", "ə", "u", "o", "i", "e", "ɨ"}


@dataclass(frozen=True)
class Persona:
    name: str
    canon: float        # chance of the careful spelling for a sound
    chat_lexicon: float # chance of using a human chat spelling when one exists
    shortcut: float     # chance that a chosen chat spelling may be an abbreviation ("nh", "tv")
    minor_drop: float   # chance of dropping the short vowel of a first, open syllable ("sbay")
    aspirate: float     # chance of writing "h" after an aspirated first letter inside a cluster
    final_r: float      # chance of typing a silent word-final រ


PERSONAS: dict[str, Persona] = {
    "formal": Persona("formal", 0.97, 0.15, 0.0, 0.0, 0.9, 0.7),
    "careful": Persona("careful", 0.85, 0.60, 0.10, 0.10, 0.5, 0.6),
    "mixed": Persona("mixed", 0.65, 0.80, 0.30, 0.25, 0.25, 0.5),
    "lazy": Persona("lazy", 0.45, 0.90, 0.60, 0.50, 0.10, 0.35),
}


def _weighted(rng: random.Random, options: Options) -> str:
    return rng.choices([o[0] for o in options], weights=[o[1] for o in options], k=1)[0]


class Typist:
    """One simulated person typing one message: a persona plus the habits sampled so far."""

    def __init__(self, resources: Resources, persona: Persona, rng: random.Random, habit: float = 0.85):
        self.res, self.persona, self.rng, self.habit = resources, persona, rng, habit
        self._habits: dict[tuple, str] = {}

    def _pick(self, key: tuple, options: Options) -> str:
        if len(options) == 1:
            return options[0][0]
        if key in self._habits and self.rng.random() < self.habit:
            return self._habits[key]
        choice = options[0][0] if self.rng.random() < self.persona.canon else _weighted(self.rng, options)
        self._habits.setdefault(key, choice)
        return choice

    def pronunciation(self, word: str) -> Pronunciation | None:
        """Pronunciation of a word, or of a compound made of lexicon words; None when unknown."""
        prons = self.res.pronunciations.get(word)
        if prons:
            return prons[0] if len(prons) == 1 else self.rng.choice(prons)
        return _compound(word, self.res.pronunciations)

    def spell(self, word: str) -> str | None:
        """A typed spelling of `word`, or None when its pronunciation is unknown."""
        p = self.persona
        chat = self.res.chat.get(word)
        if chat and self.rng.random() < p.chat_lexicon:
            pool = chat if self.rng.random() < p.shortcut else [c for c in chat if not c[2]] or chat
            return self._pick(("chat", word), [(c[0], c[1]) for c in pool])
        pron = self.pronunciation(word)
        return None if pron is None else self.spell_pronunciation(word, pron)

    def spell_pronunciation(self, word: str, pron: Pronunciation) -> str:
        p, rng, out = self.persona, self.rng, []
        last = len(pron) - 1
        for si, syl in enumerate(pron):
            vi = next((i for i, ph in enumerate(syl) if ph in VOWEL), len(syl))
            onset, vowel, coda = list(syl[:vi]), syl[vi] if vi < len(syl) else None, list(syl[vi + 1:])
            parts = self._onset(onset)
            if si == 0 and len(parts) > 1 and word[0] in ASPIRATED_LETTERS and onset[0] in ASPIRABLE \
                    and rng.random() < p.aspirate:
                parts[0] = ASPIRABLE[onset[0]]
            letters = "".join(parts)
            minor = si == 0 and last > 0 and not coda and vowel in SHORT_VOWELS and len(onset) == 1
            if vowel is not None and not (minor and rng.random() < p.minor_drop):
                if coda and (vowel, coda[0]) in RIME:
                    letters += self._pick(("rime", vowel, coda[0]), RIME[(vowel, coda[0])])
                    coda = coda[1:]
                else:
                    letters += self._pick(("v", vowel), VOWEL[vowel])
            if coda and si < last and pron[si + 1] and _same_place(coda[-1], pron[si + 1][0]) \
                    and rng.random() < 0.8:
                coda = coda[:-1]                      # សប្បាយ /sap.ɓaaj/ is typed "sabay", not "sapbay"
            for ci, ph in enumerate(coda):
                final = si == last and ci == len(coda) - 1
                if final and ph == "h" and word.endswith("ស"):
                    letters += self._pick(("coda", "h", "s"), [("s", 7), ("h", 3)])
                else:
                    letters += self._pick(("coda", ph), CODA.get(ph) or ONSET.get(ph) or [("", 1)])
            out.append(letters)
        text = "".join(out)
        if word.endswith("រ") and not text.endswith("r") and rng.random() < p.final_r:
            text += "r"
        return text

    def _onset(self, onset: list[str]) -> list[str]:
        parts, i = [], 0
        while i < len(onset):
            pair = tuple(onset[i:i + 2])
            if pair in CLUSTER:
                parts.append(self._pick(("cl",) + pair, CLUSTER[pair]))
                i += 2
            else:
                parts.append(self._pick(("on", onset[i]), ONSET.get(onset[i]) or [("", 1)]))
                i += 1
        return parts


_PLACE = {"p": "p", "ɓ": "p", "ph": "p", "t": "t", "ɗ": "t", "th": "t", "k": "k", "kh": "k", "c": "c", "ch": "c"}


def _same_place(coda: str, onset: str) -> bool:
    return coda == onset or (coda in _PLACE and _PLACE[coda] == _PLACE.get(onset))


def _compound(word: str, lexicon: dict[str, list[Pronunciation]], max_parts: int = 4) -> Pronunciation | None:
    """Pronunciation of an unlisted word that is a run of listed words (fewest parts wins)."""
    n = len(word)
    best: list[tuple[int, Pronunciation] | None] = [None] * (n + 1)
    best[0] = (0, ())
    for i in range(n):
        if best[i] is None or best[i][0] >= max_parts:
            continue
        for j in range(n, i + 1, -1):
            prons = lexicon.get(word[i:j])
            if prons and (best[j] is None or best[i][0] + 1 < best[j][0]):
                best[j] = (best[i][0] + 1, best[i][1] + prons[0])
    return best[n][1] if best[n] and best[n][0] > 1 else None
