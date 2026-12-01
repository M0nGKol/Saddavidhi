"""Khmer normalization and the comparison form used for scoring.

`normalize_khmer` and `canon` follow the rules of Samdei Type Bench (CC BY 4.0), so scores computed
here are comparable with the published ones. The character ordering comes from SIL's khnormal
(MIT), vendored in `khnormal.py`.
"""

from __future__ import annotations

import re
import unicodedata

from .khnormal import khnormal

_ASCII_DIGITS = {0x17E0 + i: str(i) for i in range(10)}  # Khmer digits ០-៩ -> 0-9
_INVISIBLE = "឴឵​⁠﻿"            # inherent vowels, ZWSP, word joiner, BOM
_SPACES = re.compile(r"[ \t 　]+")
_ALL_SPACE = re.compile(r"[\s​]+")
_COMMA = re.compile(r" *(?:(?<!\d),|,(?!\d)) *")

COENG_DA, COENG_TA = "្ដ", "្ត"
QOO_TYPE_TWO, QOO_TYPE_ONE = "ឲ", "ឱ"


def normalize_khmer(text: str) -> str:
    """Canonical Khmer: NFC, deprecated/invisible characters removed, khnormal order, ASCII digits."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("ឣ", "អ").replace("ឤ", "អា")
    for ch in _INVISIBLE:
        text = text.replace(ch, "")
    text = khnormal(text).translate(_ASCII_DIGITS)
    return _SPACES.sub(" ", text).strip()


def drop_commas(text: str) -> str:
    """Khmer marks a pause with a space: a comma becomes a space unless it sits between two digits."""
    return re.sub(r" {2,}", " ", _COMMA.sub(" ", text)).strip(" ")


def canon(text: str) -> str:
    """Form in which outputs and references are compared: normalized, no spaces, lowercase,
    coeng-DA merged into coeng-TA and ឲ merged into ឱ (both spellings are standard)."""
    text = _ALL_SPACE.sub("", normalize_khmer(text)).lower()
    return text.replace(COENG_DA, COENG_TA).replace(QOO_TYPE_TWO, QOO_TYPE_ONE)
