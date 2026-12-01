"""Chat habits applied after spelling: abbreviations, typos and stretched letters."""

from __future__ import annotations

import random

VOWELS = set("aeiou")
DIGRAPHS = ("kh", "ch", "th", "ph", "nh", "ng")
# Shares of the abbreviation operations follow the Samdei Type report (App. B.3).
ABBREVIATIONS = (("skeleton", 0.45), ("drop_vowels", 0.25), ("first_last", 0.15), ("drop_h", 0.10),
                 ("drop_second", 0.05))
_NEIGHBORS = {
    "q": "wa", "w": "qes", "e": "wrd", "r": "etf", "t": "ryg", "y": "tuh", "u": "yij", "i": "uok",
    "o": "ipl", "p": "ol", "a": "qsz", "s": "awdx", "d": "sefc", "f": "drgv", "g": "fthb",
    "h": "gyjn", "j": "hukm", "k": "jil", "l": "kop", "z": "asx", "x": "zsdc", "c": "xdfv",
    "v": "cfgb", "b": "vghn", "n": "bhjm", "m": "njk",
}


def skeleton(s: str) -> str:
    """First letter plus the consonants that follow: "sabay" -> "sby", "bong" -> "bng"."""
    return s[0] + "".join(c for c in s[1:] if c not in VOWELS)


def abbreviate(s: str, rng: random.Random) -> str:
    """One chat abbreviation of a spelling of three or more letters (unchanged when none applies)."""
    if len(s) < 3:
        return s
    op = rng.choices([a[0] for a in ABBREVIATIONS], weights=[a[1] for a in ABBREVIATIONS], k=1)[0]
    if op == "skeleton":
        sk = skeleton(s)
        if len(sk) > 2 and sk.endswith("ng"):      # bong -> bg, jong -> jg
            sk = sk[:-2] + "g"
        return sk if len(sk) >= 2 else s
    if op == "drop_vowels":
        idx = [i for i, c in enumerate(s) if c in VOWELS and 0 < i < len(s) - 1]
        if not idx:
            return s
        drop = set(rng.sample(idx, k=max(1, len(idx) // 2)))
        return "".join(c for i, c in enumerate(s) if i not in drop)
    if op == "first_last":
        return s[0] + s[-1] if s[0] != s[-1] else s
    if op == "drop_h":
        for dg in DIGRAPHS[:5]:
            if dg in s:
                return s.replace(dg, dg[0] if dg != "nh" else "n", 1)
        return s
    return s[0] + s[2:] if len(s) > 3 and s[1] not in VOWELS and s[0] not in VOWELS else s


def typo(s: str, rng: random.Random) -> str:
    """One slip of the finger: a neighbouring key, two letters swapped, a letter doubled or missed."""
    if len(s) < 3:
        return s
    i = rng.randrange(len(s))
    kind = rng.random()
    if kind < 0.4 and s[i] in _NEIGHBORS:
        return s[:i] + rng.choice(_NEIGHBORS[s[i]]) + s[i + 1:]
    if kind < 0.65 and i < len(s) - 1:
        return s[:i] + s[i + 1] + s[i] + s[i + 2:]
    if kind < 0.85:
        return s[:i] + s[i] + s[i:]
    return s[:i] + s[i + 1:]


def stretch(s: str, rng: random.Random) -> str:
    """Stretch the last letter the way chat does for emphasis: "ot" -> "ottt", "jas" -> "jasss"."""
    return s + s[-1] * rng.randint(2, 4) if s and s[-1].isalpha() else s
