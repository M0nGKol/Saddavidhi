"""Stage-2 data: ask a local LLM (Ollama) to type real Khmer sentences "the way people chat".

The model must answer with one spelling per Khmer word, so the word alignment the architecture
needs comes back with the answer. Every answer is checked before it becomes training data: the
word count must match, spellings must be plain Latin letters, and each spelling must be plausibly
close to what the rule generator would produce for that word. Rejected answers are counted, not kept.
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from collections.abc import Callable, Iterator

from ..tokens import CONVERT
from .generate import classify
from .resources import Resources
from .romanizer import PERSONAS, Typist

PROMPT = """You are a Cambodian person chatting on Messenger. Type each Khmer word below in Latin \
letters the way people really type in chat ({style}). Do not translate. Answer with JSON only: \
{{"words": ["...", "..."]}} with exactly {n} items, one per word, in the same order.

Khmer words: {words}"""
STYLES = ("careful spelling", "everyday casual spelling", "fast and lazy, with common shortcuts",
          "casual, dropping some vowels")
_SPELLING = re.compile(r"^[a-z]{1,24}$")


def ollama_client(model: str = "gemma3:12b", host: str = "http://localhost:11434",
                  timeout: int = 120) -> Callable[[str], str]:
    """A function prompt -> raw answer, using Ollama's JSON mode."""
    def call(prompt: str) -> str:
        body = json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json",
                           "options": {"temperature": 0.8}}).encode()
        req = urllib.request.Request(f"{host}/api/generate", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read())["response"]
    return call


def _distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def plausible(word: str, typed: str, res: Resources, rng: random.Random, samples: int = 8,
              max_ratio: float = 0.75) -> bool:
    """True when `typed` is close to a rule spelling or to a known chat spelling of `word`.
    Abbreviations are short, so their skeleton is compared with the skeleton of the rule spelling."""
    known = {c[0] for c in res.chat.get(word, [])}
    if typed in known:
        return True
    refs = set(known)
    for name in PERSONAS:
        typist = Typist(res, PERSONAS[name], rng)
        refs.update(filter(None, (typist.spell(word) for _ in range(samples // len(PERSONAS)))))
    if not refs:
        return False

    def skel(s: str) -> str:
        return s[0] + re.sub(r"[aeiou]", "", s[1:])

    return any(_distance(typed, r) <= max_ratio * max(len(typed), len(r))
               or (len(typed) <= 3 and skel(r).startswith(typed[0]) and set(typed) <= set(r)) for r in refs)


def romanize_sentences(sentences: Iterator[list[str]], ask: Callable[[str], str], res: Resources,
                       seed: int = 13) -> Iterator[tuple[dict | None, str]]:
    """Yield (record, status) per segmented sentence. `status` is "ok" or the reason it was rejected."""
    rng = random.Random(seed)
    for tokens in sentences:
        words = [t for t in tokens if classify(t) == "km"]
        if not words or len(words) > 24:
            yield None, "skipped"
            continue
        prompt = PROMPT.format(style=rng.choice(STYLES), n=len(words), words=" | ".join(words))
        try:
            typed = json.loads(ask(prompt))["words"]
        except (ValueError, KeyError, TypeError, OSError):
            yield None, "bad_json"
            continue
        if not isinstance(typed, list) or len(typed) != len(words):
            yield None, "wrong_count"
            continue
        typed = [str(t).strip().lower() for t in typed]
        if not all(_SPELLING.match(t) for t in typed):
            yield None, "bad_characters"
        elif not all(plausible(w, t, res, rng) for w, t in zip(words, typed, strict=True)):
            yield None, "implausible"
        else:
            yield {"w": [[t, w, CONVERT] for t, w in zip(typed, words, strict=True)], "src": "llm", "p": "llm"}, "ok"
