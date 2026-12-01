"""Scoring. `score` is the Samdei Type Bench metric: character error rate (total edit distance over
total reference length) and exact match, both on `canon` forms."""

from __future__ import annotations

import re

from .khmer.normalize import canon, drop_commas

_LATIN_WORD = re.compile(r"[A-Za-z]{2,}")


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(hyps: list[str], refs: list[str], commas: bool = True) -> dict:
    """commas=True scores outputs after `drop_commas`, as the benchmark card does for every system."""
    errors = chars = exact = 0
    for hyp, ref in zip(hyps, refs, strict=True):
        h, r = canon(drop_commas(hyp) if commas else hyp), canon(ref)
        errors += edit_distance(h, r)
        chars += max(1, len(r))
        exact += h == r
    return {"cer": round(errors / max(1, chars), 4), "exact": round(exact / max(1, len(refs)), 4), "n": len(refs)}


def english_kept(hyps: list[str], refs: list[str]) -> dict:
    """Of the Latin words a reference keeps as typed (English, brands), the share the output also keeps."""
    want = got = 0
    for hyp, ref in zip(hyps, refs, strict=True):
        words = [w.lower() for w in _LATIN_WORD.findall(ref)]
        low = hyp.lower()
        want += len(words)
        got += sum(w in low for w in words)
    return {"words": want, "kept": round(got / max(1, want), 4)}


def latin_left(hyps: list[str], refs: list[str]) -> int:
    """Latin words in the outputs that the references do not keep: typed words that were not converted."""
    n = 0
    for hyp, ref in zip(hyps, refs, strict=True):
        keep = {w.lower() for w in _LATIN_WORD.findall(ref)}
        n += sum(w.lower() not in keep for w in _LATIN_WORD.findall(hyp))
    return n
