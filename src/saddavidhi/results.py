"""Result types shared by the PyTorch and ONNX converters (no heavy imports here)."""

from __future__ import annotations

from dataclasses import dataclass, field

from .tokens import Token, assemble


@dataclass
class Word:
    typed: str
    output: str
    action: str                       # "convert" | "keep" | "pass"
    confidence: float = 1.0
    alternatives: list[str] = field(default_factory=list)


@dataclass
class Conversion:
    text: str
    words: list[Word] = field(default_factory=list)


def build_conversion(tokens: list[Token], converted: dict[int, Word]) -> Conversion:
    """Final string and per-token results. `converted` maps a token index to the model's decision;
    every other token (numbers, emoji, punctuation, Khmer script) passes through unchanged."""
    pieces, words = [], []
    for i, tok in enumerate(tokens):
        word = converted.get(i)
        if word is None:
            word = Word(tok.text, tok.text, "pass")
            pieces.append((tok.text, "punct" if tok.kind == "punct" else "km" if tok.kind == "khmer" else "kept"))
        else:
            pieces.append((word.output, "km" if word.action == "convert" else "kept"))
        words.append(word)
    return Conversion(assemble(pieces), words)
