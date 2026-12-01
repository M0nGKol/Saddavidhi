"""Build models and save/load checkpoints. A checkpoint is self-contained: weights, model
configuration and vocabulary, so inference never depends on files outside it."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from ..config import ModelConfig, model_config_from
from .baseline import BaselineModel
from .vocab import SyllableVocab
from .word_syllable import WordSyllableModel


def build_model(cfg: ModelConfig, vocab: SyllableVocab | None) -> nn.Module:
    if cfg.kind == "baseline":
        return BaselineModel(cfg)
    if cfg.kind == "word_syllable":
        if vocab is None:
            raise ValueError("the word_syllable model needs a syllable vocabulary")
        return WordSyllableModel(cfg, vocab.sizes)
    raise ValueError(f"unknown model kind: {cfg.kind!r}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path: str | Path, model: nn.Module, cfg: ModelConfig, vocab: SyllableVocab | None,
                    **extra) -> None:
    """Write atomically: a crash or a Colab disconnect mid-write never corrupts the previous file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model.state_dict(), "model_config": asdict(cfg),
                "vocab": vocab.to_json() if vocab else None, **extra}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, ModelConfig, SyllableVocab | None, dict]:
    state = torch.load(path, map_location=device, weights_only=False)
    cfg = model_config_from(state["model_config"])
    vocab = SyllableVocab.from_json(state["vocab"]) if state.get("vocab") else None
    model = build_model(cfg, vocab)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg, vocab, state
