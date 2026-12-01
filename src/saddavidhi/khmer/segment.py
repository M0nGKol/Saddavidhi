"""Khmer word segmentation (khmer-nltk CRF), loaded lazily because the model import is slow."""

from __future__ import annotations

from functools import lru_cache


@lru_cache(maxsize=1)
def _tokenizer():
    try:
        from khmernltk import word_tokenize
    except ImportError as exc:  # pragma: no cover - depends on the optional extra
        raise ImportError('Word segmentation needs khmer-nltk: pip install "saddavidhi[datagen]"') from exc
    return word_tokenize


def segment(text: str) -> list[str]:
    """Words and other tokens of a Khmer sentence, in order, without whitespace tokens."""
    return [t for t in _tokenizer()(text, return_tokens=True) if t.strip()]
