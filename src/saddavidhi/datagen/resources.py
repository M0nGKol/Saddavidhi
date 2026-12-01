"""Load the word lists the generator samples from. Every file is permissively licensed
(see DATA_LICENSE.md): Google's Khmer pronunciation lexicon (CC BY 4.0), Samdei Type's chat
lexicon, place list and English chat words (CC0), and this project's own brand list."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from ..khmer.normalize import normalize_khmer

Pronunciation = tuple[tuple[str, ...], ...]   # syllables, each a tuple of phonemes


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load_pronunciations(path: str | Path) -> dict[str, list[Pronunciation]]:
    """Google lexicon TSV: `word<TAB>phonemes`, syllables separated by " . ". Latin-script
    headwords (loanword spellings such as "malware") are skipped."""
    out: dict[str, list[Pronunciation]] = defaultdict(list)
    for line in Path(path).open(encoding="utf-8"):
        if line.startswith("#") or "\t" not in line:
            continue
        word, phones = line.rstrip("\n").split("\t")[:2]
        word = normalize_khmer(word)
        if not word or not ("ក" <= word[0] <= "ឳ"):
            continue
        pron = tuple(tuple(s.split()) for s in phones.split(" . ") if s.strip())
        if pron and pron not in out[word]:
            out[word].append(pron)
    return dict(out)


# Committed to git under data/resources; `chat_lexicon.jsonl` (your own additions) stays optional.
REQUIRED = ("samdei_chat_lexicon.jsonl", "samdei_places.jsonl", "samdei_english_chat_words.jsonl", "brands.txt")


@dataclass
class Resources:
    pronunciations: dict[str, list[Pronunciation]]
    chat: dict[str, list[tuple[str, float, bool]]] = field(default_factory=dict)  # km -> (latin, weight, abbr)
    places: list[tuple[str, list[str]]] = field(default_factory=list)             # (km, latin variants)
    english: list[str] = field(default_factory=list)
    brands: list[str] = field(default_factory=list)
    reserved: dict[str, str] = field(default_factory=dict)                        # abbreviation -> its only word

    @classmethod
    def load(cls, lexicon: str | Path, resources_dir: str | Path) -> Resources:
        d = Path(resources_dir)
        chat: dict[str, list[tuple[str, float, bool]]] = defaultdict(list)
        reserved: dict[str, str] = {}
        for pattern in ("samdei_chat_lexicon.jsonl", "chat_lexicon.jsonl"):   # the second one is your own
            for r in (_jsonl(d / pattern) if (d / pattern).exists() else []):
                km, latin = normalize_khmer(r["khmer"]), r["latin"].strip().lower()
                abbr = bool(r.get("is_abbreviation"))
                chat[km].append((latin, float(r.get("weight", 1.0)), abbr))
                if abbr:
                    reserved.setdefault(latin, km)
        places = [(normalize_khmer(r["khmer"]), [v.lower() for v in r["latin_variants"]])
                  for r in _jsonl(d / "samdei_places.jsonl")] if (d / "samdei_places.jsonl").exists() else []
        english = [r["word"] for r in _jsonl(d / "samdei_english_chat_words.jsonl") if r["word"].isalpha()] \
            if (d / "samdei_english_chat_words.jsonl").exists() else []
        brands = [ln.strip() for ln in (d / "brands.txt").read_text(encoding="utf-8").splitlines()
                  if ln.strip() and not ln.startswith("#")] if (d / "brands.txt").exists() else []
        return cls(load_pronunciations(lexicon), dict(chat), places, english, brands, reserved)
