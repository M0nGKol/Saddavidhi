"""Feasibility check for the syllable decoder: how much real Khmer text do the four slots cover?"""

from __future__ import annotations

import itertools
from collections import Counter

from ..khmer.segment import segment
from ..khmer.syllables import factor_cluster, split_clusters
from ..neural.vocab import SyllableVocab
from .generate import classify
from .sources import iter_sentences


def syllable_coverage(inputs: list[str], limit: int = 20_000, min_count: int = 5) -> dict:
    """Statistics over the Khmer words of up to `limit` sentences."""
    words: Counter = Counter()
    for sent in itertools.islice(iter_sentences(inputs), limit):
        words.update(t for t in segment(sent) if classify(t) == "km")
    clusters = raw = chars = steps = clean_words = 0
    vocab = SyllableVocab.build(itertools.chain.from_iterable([w] * n for w, n in words.items()), min_count)
    for word, n in words.items():
        parts = split_clusters(word)
        bad = sum(factor_cluster(c) is None for c in parts)
        clusters += n * len(parts)
        raw += n * bad
        chars += n * len(word)
        steps += n * len(vocab.encode(word))
        clean_words += n * (bad == 0)
    total = sum(words.values())
    return {
        "sentences": limit, "word_tokens": total, "word_types": len(words),
        "clusters_factored": round(1 - raw / max(1, clusters), 5),
        "words_fully_factored": round(clean_words / max(1, total), 5),
        "chars_per_word": round(chars / max(1, total), 2),
        "steps_per_word": round(steps / max(1, total), 2),
        "decoder_steps_saved": round(1 - steps / max(1, chars), 3),
        "slot_vocab": {"base": vocab.sizes[0], "sub": vocab.sizes[1], "vowel": vocab.sizes[2], "mark": vocab.sizes[3]},
    }
